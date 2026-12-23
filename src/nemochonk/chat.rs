//! `rustingstrata generate|chat|serve` for NemoChonk Nano: the engine's sampler, the thinking budget and the
//! template's reasoning effort; the projections and resident experts on the GPU when it is open, the K/V and the
//! recurrent state kept across requests while the new prompt extends them.
//! Tool calls (`[TOOL_CALLS]name[ARGS]{..}`) go out as OpenAI `tool_calls`, `tool_choice` is enforced; images are refused.
use super::forward::NemoModel;
use crate::{chat::{Json, Msg}, gguf::Gguf, ops::Sampler, tokenizer::Tokenizer};
use anyhow::{Context, Result, bail, ensure};
use std::io::{BufRead, Write};

const THINK: &str = "[THINK]";
const THINK_END: &str = "[/THINK]";
const EOS_TEXT: &str = "</s>";
const CALLS: &str = "[TOOL_CALLS]";
const ARGS: &str = "[ARGS]";

pub use crate::deepseek::chat::gpu_defaults;

/// The levels the template knows; it raises on any other (`effort` maps the API's levels onto these).
pub const EFFORTS: [&str; 3] = ["low", "high", "max"];

/// The template's `reasoning_effort` (low, high or max; default high) for a request's thinking switch and effort: the
/// API's level names in any case, and numbers from 0 to 1 in thirds. The template has no level without reasoning:
/// "none" and thinking off give low. A value it cannot place gives the default.
pub fn effort(think: Option<bool>, requested: Option<&str>) -> &'static str {
    if think == Some(false) { return "low"; }
    let Some(r) = requested else { return "high" };
    match r.to_ascii_lowercase().as_str() {
        "none" | "off" | "minimal" | "low" => "low",
        "medium" | "high" => "high",
        "xhigh" | "max" => "max",
        x => match x.parse::<f32>() {
            Ok(f) if (0.0..1.0 / 3.0).contains(&f) => "low",
            Ok(f) if (2.0 / 3.0..=1.0).contains(&f) => "max",
            _ => "high",
        },
    }
}

/// Jinja's `tojson` as llama.cpp and jinja2 print it for this template: `", "` and `": "`, non-ASCII kept, numbers
/// as written (`Json::dump` prints floats as `%g`, which would change call arguments the model wrote).
fn dump(j: &Json) -> String {
    match j {
        Json::Num(n) => n.to_string(),
        Json::Arr(a) => format!("[{}]", a.iter().map(dump).collect::<Vec<_>>().join(", ")),
        Json::Obj(o) => format!("{{{}}}", o.iter().map(|(k, v)| format!("{}: {}", serde_json::to_string(k).unwrap(), dump(v))).collect::<Vec<_>>().join(", ")),
        j => j.dump(),
    }
}

/// The GGUF's chat template as llama.cpp renders it (its Ministral 3 handler: a message's `reasoning_content` becomes a
/// thinking block before its text), BOS included; it has no generation prompt: the reply follows `[/INST]` or
/// `[/TOOL_RESULTS]` directly. An assistant message last is a start of the reply the model continues (llama.cpp's
/// continuation: its thinking block, empty or not, then its text, no `</s>`; with reasoning and no text the thinking
/// block stays open, so the model goes on reasoning). Content given as parts is joined without a separator, as the
/// template loops over them. An effort the template does not know, a system message after the first and images are
/// refused, as the template raises on them.
// ponytail: the template's role-alternation check is not enforced.
pub fn render(msgs: &[Msg], tools: &[Json], effort: &str) -> Result<String> {
    ensure!(EFFORTS.contains(&effort), "reasoning_effort should be one of low, high, max, got {effort:?}");
    let text = msg_text;
    let think = |m: &Msg| m.reasoning.as_deref().filter(|r| !r.is_empty()).map_or(String::new(), |r| format!("{THINK}{r}{THINK_END}"));
    ensure!(msgs.iter().all(|m| m.images.is_empty() || m.role == "user"), "images are supported on user messages only");
    let mut s = String::from("<s>");
    let sys = msgs.first().filter(|m| m.role == "system");
    if let Some(m) = sys { s += &format!("[SYSTEM_PROMPT]{}{}[/SYSTEM_PROMPT]", think(m), text(m)); }
    if !tools.is_empty() { s += &format!("[AVAILABLE_TOOLS]{}[/AVAILABLE_TOOLS]", dump(&Json::Arr(tools.to_vec()))); }
    s += &settings(effort);
    let rest = &msgs[sys.is_some() as usize..];
    for (i, m) in rest.iter().enumerate() {
        match m.role.as_str() {
            "user" => s += &format!("[INST]{}[/INST]", if m.images.is_empty() { text(m) } else { m.content.replace(crate::chat::IMAGE_MARK, "[IMG]") }),
            "assistant" if i + 1 == rest.len() && m.calls.is_empty() => {
                let r = m.reasoning.as_deref().unwrap_or("");
                s += &if continues_thinking(msgs) { format!("{THINK}{r}") } else { format!("{THINK}{r}{THINK_END}{}", text(m)) };
            }
            "assistant" => {
                ensure!(!text(m).is_empty() || m.reasoning.as_deref().is_some_and(|r| !r.is_empty()) || !m.calls.is_empty(),
                    "an assistant message needs content, reasoning or tool calls");
                s += &think(m);
                s += &text(m);
                for c in &m.calls { s += &format!("{CALLS}{}{ARGS}{}", c.name, dump(&c.args)); }
                s += EOS_TEXT;
            }
            "tool" => s += &format!("[TOOL_RESULTS]{}[/TOOL_RESULTS]", text(m)),
            role => bail!("expected user, assistant, tool or initial system messages, got {role:?}"),
        }
    }
    Ok(s)
}

/// Track the raw JSON prefix sent for one [TOOL_CALLS] body. Keep the outer closing
/// brace until parse_calls accepts the entire reply, including any parallel calls.
#[derive(Default)]
struct CallStream {
    sent: usize,
    depth: usize,
    quoted: bool,
    escaped: bool,
}

impl CallStream {
    fn delta(&mut self, seq: u64, index: usize, body: &str, tools: &[Json]) -> Option<serde_json::Value> {
        use serde_json::json;
        let (name, args) = body.split_once(ARGS)?;
        let (name, args) = (name.trim(), args.trim_start());
        let first = self.sent == 0;
        if first && (!args.starts_with('{') || !known_tool(name, tools)) { return None; }

        let start = self.sent;
        for byte in args[start..].bytes() {
            match byte {
                _ if self.escaped => self.escaped = false,
                b'\\' if self.quoted => self.escaped = true,
                b'"' => self.quoted = !self.quoted,
                b'{' if !self.quoted => self.depth += 1,
                b'}' if !self.quoted && self.depth == 1 => break,
                b'}' if !self.quoted => self.depth -= 1,
                _ => {}
            }
            self.sent += 1;
        }
        let piece = &args[start..self.sent];
        if first {
            Some(json!({"index": index, "id": format!("call_{seq}_{index}"), "type": "function",
                "function": {"name": name, "arguments": piece}}))
        } else {
            (!piece.is_empty()).then(|| json!({"index": index, "function": {"arguments": piece}}))
        }
    }
}

fn known_tool(name: &str, tools: &[Json]) -> bool {
    tools.is_empty() || tools.iter().any(|t| t.get("function").get("name").as_str() == Some(name))
}

/// The calls of a reply, one `name[ARGS]{json}` body each (the text after each `[TOOL_CALLS]` token): (name,
/// arguments) each. None when a body has no `[ARGS]`, names a tool outside `tools` (all names allowed when empty), or
/// its arguments are not a JSON object; only the first call when `parallel` is false.
pub fn parse_calls(bodies: &[String], tools: &[Json], parallel: bool) -> Option<Vec<(String, String)>> {
    let calls: Option<Vec<_>> = bodies.iter().take(if parallel { usize::MAX } else { 1 }).map(|b| {
        let (name, args) = b.split_once(ARGS)?;
        let (name, args) = (name.trim(), args.trim());
        (known_tool(name, tools) && serde_json::from_str::<serde_json::Value>(args).is_ok_and(|v| v.is_object())).then(|| (name.to_string(), args.to_string()))
    }).collect();
    calls.filter(|c| !c.is_empty())
}

/// A message's text as the template sees it: its text parts joined without a separator, else its content.
fn msg_text(m: &Msg) -> String { m.texts.as_ref().map_or_else(|| m.content.clone(), |t| t.concat()) }

/// The prompt ends inside a thinking block: the last message is the assistant's, with reasoning and no text or calls
/// (llama.cpp's reasoning continuation).
pub fn continues_thinking(msgs: &[Msg]) -> bool {
    msgs.last().is_some_and(|m| m.role == "assistant" && m.calls.is_empty() && m.reasoning.as_deref().is_some_and(|r| !r.is_empty()) && msg_text(m).is_empty())
}

fn settings(effort: &str) -> String { format!("[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS]") }

/// What a reply token belongs to: the reasoning (`[THINK]` as the reply's first token to `[/THINK]`), the answer, or
/// the tool calls (from the first `[TOOL_CALLS]` token on).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Part { Think, Text, Call }

/// Splits reply tokens into parts and text pieces, as llama.cpp's Ministral 3 parser: `[THINK]` as the first token
/// opens the reasoning, `[/THINK]` closes it, each `[TOOL_CALLS]` token starts a call (an empty piece of the call part;
/// the call's text follows). Other markers are text. The text of each part is decoded as a whole, so a piece never
/// ends inside a character. The whitespace right after `[/THINK]` is dropped.
struct Parts { marks: [Option<u32>; 3], part: Part, buf: Vec<u32>, shown: usize, first: bool, lead: bool }

impl Parts {
    fn new(tok: &Tokenizer) -> Self {
        Parts { marks: [THINK, THINK_END, CALLS].map(|t| tok.token_id(t)), part: Part::Text, buf: vec![], shown: 0, first: true, lead: false }
    }

    /// Takes token `t`; false when `piece` asked to stop.
    fn push(&mut self, tok: &Tokenizer, t: u32, piece: &mut impl FnMut(Part, &str) -> bool) -> bool {
        let first = std::mem::take(&mut self.first);
        let to = match self.marks.iter().position(|&m| m == Some(t)) {
            Some(0) if first => Some(Part::Think),
            Some(1) if self.part == Part::Think => Some(Part::Text),
            Some(2) => Some(Part::Call),
            _ => None,
        };
        if let Some(p) = to {
            (self.part, self.shown, self.lead) = (p, 0, p == Part::Text);
            self.buf.clear();
            return p != Part::Call || piece(p, "");
        }
        self.buf.push(t);
        let s = tok.decode(&self.buf).unwrap_or_default();
        if !s.ends_with('\u{FFFD}') && s.len() > self.shown && s.is_char_boundary(self.shown) {
            let mut p = &s[self.shown..];
            if self.lead { p = p.trim_start(); self.lead = p.is_empty(); }
            if !p.is_empty() && !piece(self.part, p) { return false; }
            self.shown = s.len();
        }
        true
    }
}

/// What `decode` forces on top of sampling: the thinking budget (`[/THINK]` after `budget` reasoning tokens, 0: no
/// limit), a tool call for `tool_choice` "required" or a named function (`[TOOL_CALLS]`, for a named one also its name
/// and `[ARGS]`, right after the think block or at once without one, EOS held off until then, and the first call's
/// arguments held to a JSON object, the function's parameter schema when named), and no tool call for "none"
/// (`[TOOL_CALLS]` banned).
#[derive(Default)]
pub struct Steer {
    budget: usize,
    think_n: usize,
    call: Option<Vec<u32>>,
    args: Option<crate::grammar::Constraint>,
    ban: Option<u32>,
    queue: std::collections::VecDeque<u32>,
    /// [THINK], [/THINK], [ARGS]
    ids: [Option<u32>; 3],
    eos: Vec<u32>,
    /// The prompt ends inside a thinking block (an assistant message last with reasoning and no text): the reply
    /// starts in the reasoning.
    pub think_open: bool,
}

impl Steer {
    pub fn new(tok: &Tokenizer, budget: usize) -> Self {
        Steer { budget, ids: [THINK, THINK_END, ARGS].map(|t| tok.token_id(t)), eos: tok.eos_ids(), ..Default::default() }
    }

    /// `new` with the request's `thinking_budget` (else `budget`) and `tool_choice`.
    pub fn for_request(tok: &Tokenizer, q: &crate::serve::ChatRequest, budget: usize) -> Result<Self> {
        let mut s = Steer::new(tok, q.thinking_budget.unwrap_or(budget));
        let calls = tok.token_id(CALLS);
        if !q.tool_calls || q.tools.is_empty() { s.ban = calls; }
        if !q.tool_calls || !q.tool_required || q.tools.is_empty() { return Ok(s); }
        let mut call: Vec<u32> = calls.into_iter().collect();
        let mut schema = None;
        if let Some(name) = &q.tool_name {
            let f = q.tools.iter().map(|t| t.get("function")).find(|f| f.get("name").as_str() == Some(name.as_str()))
                .with_context(|| format!("tool_choice names {name:?}, which is not among the tools"))?;
            call.extend(tok.encode(name)?);
            call.extend(s.ids[2]);
            schema = Some(dump(f.get("parameters"))).filter(|p| p.contains("\"properties\""));
        }
        let rf = match schema {
            Some(p) => format!(r#"{{"type": "json_schema", "json_schema": {{"schema": {p}}}}}"#),
            None => r#"{"type": "json_object"}"#.into(),
        };
        let g = crate::grammar::response_format(&serde_json::from_str(&rf)?)?.context("tool arguments grammar")?;
        s.args = crate::grammar::Constraint::of(&[], Some(std::sync::Arc::new(g)), tok)?;
        s.call = Some(call);
        Ok(s)
    }

    /// The token to force at step `i` of the reply, now in `part`; bans what may not come next in `logits`.
    fn next(&mut self, i: usize, part: Part, logits: &mut [f32]) -> Option<u32> {
        if let Some(b) = self.ban { logits[b as usize] = f32::NEG_INFINITY; }
        // A forced call starts the reply unless a think block comes first: the first token is [THINK] or the call's
        // [TOOL_CALLS], whichever the sampler picks (`took` queues the rest of the call).
        if i == 0 && !self.think_open && let Some(c) = &self.call && let Some(&first) = c.first() {
            for (t, l) in logits.iter_mut().enumerate() { if t as u32 != first && Some(t as u32) != self.ids[0] { *l = f32::NEG_INFINITY; } }
        }
        if self.call.is_some() { for &e in &self.eos { logits[e as usize] = f32::NEG_INFINITY; } }
        if self.budget > 0 && part == Part::Think && self.think_n >= self.budget && self.queue.is_empty() { self.queue.extend(self.ids[1]); }
        self.queue.pop_front()
    }

    /// Token `t` moved the reply from part `was` to `now`.
    fn took(&mut self, t: u32, was: Part, now: Part, smp: &mut Sampler) {
        if was == Part::Think && now == Part::Think { self.think_n += 1; }
        if was == Part::Think && now == Part::Text && let Some(c) = self.call.take() { self.queue.extend(c); }
        // the forced call's [TOOL_CALLS] opened the reply or ended the reasoning: its name and [ARGS] follow
        if was != Part::Call && now == Part::Call && let Some(c) = self.call.take() { self.queue.extend(c.into_iter().skip(1)); }
        // the model calls by itself
        if now == Part::Call { self.call = None; }
        if now == Part::Call && Some(t) == self.ids[2] && let Some(a) = self.args.take() { smp.limit = Some(a); }
    }
}

/// A grammar (`response_format`) holds for the answer: the first token may open a think block, and then the grammar
/// holds from its end on; any other first token is the grammar's. Decided on the token the sampler takes, not the argmax.
/// `think_open`: the reply starts inside a think block, and the grammar holds from its end on.
fn think_or_grammar(smp: &mut Sampler, tok: &Tokenizer, think_open: bool) {
    if let (Some(c), Some(open), Some(close)) = (smp.limit.as_mut(), tok.token_id(THINK), tok.token_id(THINK_END)) {
        if think_open { c.after_think(close) } else { c.may_think(open, close) }
    }
}


/// Longest suffix of `hist` (at least 3 tokens) that occurred earlier, via the trigram index:
/// the continuation tokens after the matched occurrence (up to `max_d`).
fn suffix_draft(hist: &[u32], index: &std::collections::HashMap<(u32, u32, u32), Vec<usize>>, max_d: usize) -> Vec<u32> {
    let n = hist.len();
    if n < 4 { return vec![]; }
    let key = (hist[n - 3], hist[n - 2], hist[n - 1]);
    let Some(cands) = index.get(&key) else { return vec![] };
    let mut best: Option<(usize, usize)> = None;
    for &e in cands {
        if e + 1 >= n { continue; }
        let mut l = 3usize;
        while l < n && e >= l && hist[n - 1 - l] == hist[e - l] { l += 1; }
        if best.is_none_or(|(bl, _)| l > bl) { best = Some((l, e)); }
    }
    let Some((_, e)) = best else { return vec![] };
    hist[e + 1..(e + 1 + max_d).min(n)].to_vec()
}

/// Speculative `decode`: sample a guaranteed token, draft a few more from the token suffix,
/// verify them in one batched forward, and roll back on the first rejection. Acceptance is
/// exact speculative sampling (greedy: argmax must match), so the output distribution is
/// unchanged. Falls back to plain steps when a grammar or forced call intervenes, when the
/// thinking budget would fire mid-round, or when drafts stop being accepted.
fn decode_spec(m: &mut NemoModel, tok: &Tokenizer, smp: &mut Sampler, steer: &mut Steer, mut logits: Vec<f32>, n: usize, mut piece: impl FnMut(Part, &str) -> bool) -> (Vec<u32>, bool) {
    let eos = tok.eos_ids();
    let (mut parts, mut out) = (Parts::new(tok), vec![]);
    if steer.think_open { (parts.part, parts.first) = (Part::Think, false); }
    think_or_grammar(smp, tok, steer.think_open);
    let prev_host = m.force_host();
    let mut hist: Vec<u32> = m.toks.clone();
    let mut index: std::collections::HashMap<(u32, u32, u32), Vec<usize>> = Default::default();
    for i in 2..hist.len() { index.entry((hist[i - 2], hist[i - 1], hist[i])).or_default().push(i); }
    macro_rules! push_hist {
        ($t:expr) => {{ let t = $t; hist.push(t); let l = hist.len(); if l >= 3 { index.entry((hist[l - 3], hist[l - 2], hist[l - 1])).or_default().push(l - 1); } }};
    }
    macro_rules! rand01 {
        () => {{
            let mut r = smp.rng;
            r ^= r << 13; r ^= r >> 7; r ^= r << 17;
            smp.rng = if r == 0 { 1 } else { r };
            (smp.rng >> 11) as f64 / (1u64 << 53) as f64
        }};
    }
    let mut i = 0usize;
    let mut ema = 3.0f32;
    let mut rounds = 0usize;
    let mut spec_on = true;
    let result = 'outer: loop {
        if i >= n { break (out, false); }
        let budget_force = steer.budget > 0 && parts.part == Part::Think && steer.think_n >= steer.budget && steer.queue.is_empty();
        if !spec_on || budget_force || smp.limit.is_some() || steer.call.is_some() {
            let next = match steer.next(i, parts.part, &mut logits) {
                Some(t) => { smp.note(t as usize); t }
                None => smp.pick(&logits).unwrap_or_else(|_| crate::ops::argmax(&logits)) as u32,
            };
            if eos.contains(&next) { break 'outer (out, true); }
            out.push(next);
            crate::term::decoded(1);
            let was = parts.part;
            if !parts.push(tok, next, &mut piece) { break 'outer (out, false); }
            steer.took(next, was, parts.part, smp);
            push_hist!(next);
            i += 1;
            if i < n { logits = m.step(next); }
            continue 'outer;
        }
        // MTP round: the draft head proposes a chain from the last fed token and its hidden
        // state; the main model verifies the whole chain in one batched forward.
        if m.has_mtp() && m.last_hidden.is_some() && steer.queue.is_empty()
            && std::env::var_os("STRATA_NEMO_NOMTP").is_none() && i < n
        {
            let depth: usize = std::env::var("STRATA_NEMO_MTP_DEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
            let t_round = std::time::Instant::now();
            let room = n - i;
            let k_draft = room.min(depth.max(1));
            let mtp_snap = m.mtp_snapshot();
            let t_draft = std::time::Instant::now();
            let mut drafts: Vec<u32> = Vec::with_capacity(k_draft);
            let mut qs: Vec<Vec<(usize, f32)>> = Vec::with_capacity(k_draft);
            let mut cur_tok = *hist.last().unwrap();
            let prev_hidden = m.last_hidden.clone().unwrap();
            let mut hid = prev_hidden.clone();
            for _ in 0..k_draft {
                let (lg, hout) = m.mtp_step(cur_tok, &hid);
                let mut q_smp = smp.clone();
                let qp = q_smp.probs_mut(&mut lg.clone());
                let tot: f32 = qp.iter().map(|&(_, p)| p).sum();
                let mut u = (rand01!() as f32) * tot;
                let mut d = qp.last().map(|&(tt, _)| tt as u32).unwrap_or(0);
                for &(tt, pp) in &qp { if u < pp { d = tt as u32; break; } u -= pp; }
                drafts.push(d);
                qs.push(qp);
                cur_tok = d;
                hid = hout;
            }
            let draft_ms = t_draft.elapsed().as_secs_f64() * 1e3;
            let snap = m.snapshot();
            let t_verify = std::time::Instant::now();
            let (all_logits, _) = m.forward_all(&drafts, true);
            let vocab = all_logits.len() / drafts.len();
            let mut work = smp.clone();
            let mut emitted: Vec<u32> = Vec::with_capacity(k_draft + 1);
            let mut replacement: Option<u32> = None;
            for (j, &d) in drafts.iter().enumerate() {
                // Position j predicts the next token, not the input at j.
                let mut lg = if j == 0 { logits.clone() } else { all_logits[(j - 1) * vocab..j * vocab].to_vec() };
                if let Some(b) = steer.ban { lg[b as usize] = f32::NEG_INFINITY; }
                let probs = work.probs_mut(&mut lg);
                let pd = probs.iter().find(|&&(tt, _)| tt as u32 == d).map(|&(_, pp)| pp).unwrap_or(0.0);
                let acc = if smp.temp <= 0.0 {
                    probs.first().is_some_and(|&(tt, _)| tt as u32 == d)
                } else {
                    let qd = qs[j].iter().find(|&&(tt, _)| tt as u32 == d).map(|&(_, pp)| pp).unwrap_or(0.0);
                    qd > 0.0 && (rand01!() as f32) < (pd / qd).min(1.0)
                };
                if acc {
                    work.note(d as usize);
                    emitted.push(d);
                } else {
                    let r = if smp.temp <= 0.0 {
                        probs.first().map(|&(tt, _)| tt as u32).unwrap_or(d)
                    } else {
                        // residual max(0, p - q), normalized
                        let qget = |tt: usize| qs[j].iter().find(|&&(x, _)| x == tt).map(|&(_, pp)| pp).unwrap_or(0.0);
                        let mut res: Vec<(u32, f32)> = probs.iter().map(|&(tt, pp)| (tt as u32, (pp - qget(tt)).max(0.0))).collect();
                        let tot: f32 = res.iter().map(|&(_, pp)| pp).sum();
                        if tot <= 0.0 { probs.first().map(|&(tt, _)| tt as u32).unwrap_or(d) } else {
                            let mut u = (rand01!() as f32) * tot;
                            let mut pick = res.pop().map(|x| x.0).unwrap_or(d);
                            for (tt, pp) in res { if u < pp { pick = tt; break; } u -= pp; }
                            pick
                        }
                    };
                    emitted.push(r);
                    replacement = Some(r);
                    break;
                }
            }
            rounds += 1;
            if std::env::var_os("STRATA_NEMO_MTP_STATS").is_some() {
                eprintln!("MTP round: drafted {} accepted {} draft {:.0} ms verify {:.0} ms total {:.0} ms", drafts.len(), emitted.len() - usize::from(replacement.is_some()), draft_ms, t_verify.elapsed().as_secs_f64() * 1e3, t_round.elapsed().as_secs_f64() * 1e3);
            }
            ema = 0.7 * ema + 0.3 * (emitted.len().saturating_sub(1)) as f32;
            let mut ended = false;
            let mut stop = false;
            for &tt in &emitted {
                if eos.contains(&tt) { ended = true; break; }
                out.push(tt);
                crate::term::decoded(1);
                let was = parts.part;
                if !parts.push(tok, tt, &mut piece) { stop = true; break; }
                steer.took(tt, was, parts.part, smp);
                push_hist!(tt);
                smp.note(tt as usize);
                i += 1;
            }
            if ended { break 'outer (out, true); }
            if stop { break 'outer (out, false); }
            match replacement {
                Some(_) => {
                    m.restore(snap);
                    m.mtp_truncate(mtp_snap);
                    let (lg, hs) = m.forward_all(&emitted, true);
                    logits = lg[lg.len() - vocab..].to_vec();
                    for (tt, hh) in hist[hist.len() - emitted.len() - 1..].iter().zip(
                        std::iter::once(&prev_hidden).chain(hs.iter()).take(emitted.len())) { let _ = m.mtp_step(*tt, hh); }
                }
                None => { logits = all_logits[all_logits.len() - vocab..].to_vec(); }
            }
            if rounds >= 3 && ema < 0.5 { spec_on = false; }
            continue 'outer;
        }
        let t0 = match steer.next(i, parts.part, &mut logits) {
            Some(t) => { smp.note(t as usize); t }
            None => smp.pick(&logits).unwrap_or_else(|_| crate::ops::argmax(&logits)) as u32,
        };
        if eos.contains(&t0) { break 'outer (out, true); }
        push_hist!(t0);
        let room = n - i - 1;
        let mut drafts = if room == 0 { vec![] } else { suffix_draft(&hist, &index, room.min(3)) };
        if steer.budget > 0 && parts.part == Part::Think && steer.think_n + drafts.len() >= steer.budget { drafts.clear(); }
        if drafts.is_empty() {
            out.push(t0);
            crate::term::decoded(1);
            let was = parts.part;
            if !parts.push(tok, t0, &mut piece) { break 'outer (out, false); }
            steer.took(t0, was, parts.part, smp);
            i += 1;
            if i < n { logits = m.step(t0); }
            continue 'outer;
        }
        let snap = m.snapshot();
        let mut vin: Vec<u32> = Vec::with_capacity(drafts.len() + 1);
        vin.push(t0);
        vin.extend_from_slice(&drafts);
        let (all_logits, _) = m.forward_all(&vin, true);
        let vocab = all_logits.len() / vin.len();
        let mut accepted: Vec<u32> = vec![t0];
        let mut replacement: Option<u32> = None;
        for (j, &d) in drafts.iter().enumerate() {
            let mut lg = all_logits[j * vocab..(j + 1) * vocab].to_vec();
            if let Some(b) = steer.ban { lg[b as usize] = f32::NEG_INFINITY; }
            let probs = smp.probs_mut(&mut lg);
            let pd = probs.iter().find(|&&(t, _)| t as u32 == d).map(|&(_, p)| p).unwrap_or(0.0);
            let acc = if smp.temp <= 0.0 {
                probs.first().is_some_and(|&(t, _)| t as u32 == d)
            } else {
                (rand01!() as f32) < pd
            };
            if acc {
                smp.note(d as usize);
                accepted.push(d);
            } else {
                let r = if smp.temp <= 0.0 {
                    probs.first().map(|&(t, _)| t as u32).unwrap_or(d)
                } else {
                    let tot: f32 = probs.iter().filter(|&&(t, _)| t as u32 != d).map(|&(_, p)| p).sum();
                    let u = rand01!() * tot as f64;
                    let mut acc2 = 0.0f64;
                    let mut pick = d;
                    for &(t, p) in &probs {
                        if t as u32 == d { continue; }
                        acc2 += p as f64;
                        if u < acc2 { pick = t as u32; break; }
                    }
                    pick
                };
                smp.note(r as usize);
                replacement = Some(r);
                break;
            }
        }
        let n_acc = accepted.len() - 1;
        ema = 0.7 * ema + 0.3 * n_acc as f32;
        rounds += 1;
        if rounds >= 3 && ema < 1.0 { spec_on = false; }
        let mut produced: Vec<u32> = accepted;
        if let Some(r) = replacement { produced.push(r); }
        let mut ended = false;
        let mut stop = false;
        for (idx, &t) in produced.iter().enumerate() {
            if eos.contains(&t) { ended = true; break; }
            out.push(t);
            crate::term::decoded(1);
            let was = parts.part;
            if !parts.push(tok, t, &mut piece) { stop = true; break; }
            steer.took(t, was, parts.part, smp);
            if idx > 0 { push_hist!(t); }
            i += 1;
        }
        if ended { break 'outer (out, true); }
        if stop { break 'outer (out, false); }
        if replacement.is_some() {
            m.restore(snap);
            let (lg, _) = m.forward_all(&produced, false);
            logits = lg;
        } else {
            logits = all_logits[all_logits.len() - vocab..].to_vec();
        }
    };
    let _ = prev_host;
    result
}

fn decode(m: &mut NemoModel, tok: &Tokenizer, smp: &mut Sampler, steer: &mut Steer, logits: Vec<f32>, n: usize, piece: impl FnMut(Part, &str) -> bool) -> (Vec<u32>, bool) {
    if smp.limit.is_none() && steer.call.is_none() && smp.think_temp.is_none() && smp.answer_temp.is_none()
        && std::env::var_os("STRATA_NEMO_NOSPEC").is_none() {
        return decode_spec(m, tok, smp, steer, logits, n, piece);
    }
    decode_plain(m, tok, smp, steer, logits, n, piece)
}

/// Samples up to `n` tokens after `logits`, stepping each through the model, with what `steer` forces; `piece` gets
/// each new piece of text with its part (see `Parts`) and returns false to stop. Returns the tokens and whether the
/// model ended the reply itself (EOS).
fn decode_plain(m: &mut NemoModel, tok: &Tokenizer, smp: &mut Sampler, steer: &mut Steer, mut logits: Vec<f32>, n: usize, mut piece: impl FnMut(Part, &str) -> bool) -> (Vec<u32>, bool) {
    let eos = tok.eos_ids();
    let base = smp.temp;
    let (mut parts, mut out) = (Parts::new(tok), vec![]);
    if steer.think_open { (parts.part, parts.first) = (Part::Think, false); }
    think_or_grammar(smp, tok, steer.think_open);
    for i in 0..n {
        if smp.think_temp.is_some() || smp.answer_temp.is_some() { smp.temp = smp.phase_temp(parts.part == Part::Think, base); }
        let next = match steer.next(i, parts.part, &mut logits) {
            Some(t) => { smp.note(t as usize); t }
            None => smp.pick(&logits).unwrap_or_else(|_| crate::ops::argmax(&logits)) as u32,
        };
        if eos.contains(&next) { return (out, true); }
        out.push(next);
        crate::term::decoded(1);
        let was = parts.part;
        if !parts.push(tok, next, &mut piece) { return (out, false); }
        steer.took(next, was, parts.part, smp);
        if i + 1 < n { logits = m.step(next); }
    }
    (out, false)
}

fn show(s: &str) -> bool {
    print!("{s}");
    std::io::stdout().flush().is_ok()
}

/// `rustingstrata generate`: raw prompt (no template, BOS in front), sampled with `smp`, prints the continuation.
pub fn generate(g: &Gguf, prompt: &str, n: usize, mut smp: Sampler) -> Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = NemoModel::new(g)?;
    if std::env::var_os("STRATA_NEMO_WARM_EXPERTS").is_some() { m.warm_experts(); }
    let max_ctx = m.cfg.n_ctx;
    let ids = tok.encode_special(prompt, true)?;
    ensure!(ids.len() < max_ctx, "{}", crate::serve::too_long(ids.len(), max_ctx));
    if std::env::var_os("STRATA_DS_TRACE").is_some() { crate::say!("prompt tokens: {ids:?}"); }
    let logits = m.prefill(&ids);
    // A raw prompt: the text of every part is printed, the marker tokens ([THINK] first, [/THINK], [TOOL_CALLS]) are not.
    let (out, _) = decode(&mut m, &tok, &mut smp, &mut Steer::default(), logits, n.min(max_ctx - ids.len()), |_, s| show(s));
    if std::env::var_os("STRATA_DS_TRACE").is_some() { crate::say!("\noutput tokens: {out:?}"); }
    println!();
    Ok(())
}

/// `rustingstrata chat`: the first turn renders the template, later turns add the end of the reply and the next user
/// turn to the cache. Reasoning prints dimmed in brackets; `budget` caps it.
pub fn chat(g: &Gguf, system: Option<String>, n: usize, effort: &str, smp: Sampler, budget: usize) -> Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = NemoModel::new(g)?;
    if std::env::var_os("STRATA_NEMO_WARM_EXPERTS").is_some() { m.warm_experts(); }
    let max_ctx = m.cfg.n_ctx;
    let mut rng = smp.rng;
    let stdin = std::io::stdin();
    loop {
        print!("{}", crate::term::prompt());
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 { break; }
        let line = line.trim_end();
        if line.is_empty() { continue; }
        // First turn: the full template. Later turns: the cache holds everything up to the reply (thinking included),
        // so only the end token and the next user turn go in.
        let text = if m.toks.is_empty() {
            let msgs: Vec<Msg> = system.iter().map(|s| Msg::new("system", s)).chain([Msg::new("user", line)]).collect();
            render(&msgs, &[], effort)?
        } else {
            format!("{EOS_TEXT}[INST]{line}[/INST]")
        };
        let ids = tok.encode(&text)?;
        if m.toks.len() + ids.len() >= max_ctx {
            println!("context is full ({max_ctx} tokens); restart the chat");
            break;
        }
        let logits = m.prefill(&ids);
        let left = max_ctx - m.toks.len();
        // A fresh sampler a turn (the penalties count this reply only), the random state going on from the last one.
        let (mut turn, mut last) = (Sampler { rng, ..smp.clone() }, Part::Text);
        decode(&mut m, &tok, &mut turn, &mut Steer::new(&tok, budget), logits, n.min(left), |p, s| {
            if p != last {
                let on = crate::term::out();
                print!("{}", match (last, p) {
                    (_, Part::Think) => if on { "\x1b[2m[" } else { "[" },
                    (Part::Think, _) => if on { "]\x1b[0m\n" } else { "]\n" },
                    _ => "\n",
                });
                last = p;
            }
            show(s)
        });
        rng = turn.rng;
        if last == Part::Think { print!("{}", if crate::term::out() { "]\x1b[0m" } else { "]" }); }
        println!();
    }
    Ok(())
}

/// The request's sampling fields over the server's sampler `smp`, and its grammar. As the main engine's server: the
/// random state starts from the request's `seed`, else the server's `seed`, else the clock, so requests without one
/// differ; DRY gets the model's breaker tokens (`name` keys their cache).
fn request_sampler(smp: &Sampler, q: &crate::serve::ChatRequest, tok: &Tokenizer, name: &str, seed: Option<u64>) -> Result<Sampler> {
    let mut smp = smp.clone();
    if let Some(t) = q.temperature { smp.temp = t; }
    if let Some(t) = q.think_temperature { smp.think_temp = Some(t); }
    if let Some(t) = q.answer_temperature { smp.answer_temp = Some(t); }
    if let Some(k) = q.top_k { smp.top_k = k; }
    if let Some(p) = q.top_p { smp.top_p = p; }
    if let Some(p) = q.min_p { smp.min_p = p; }
    if let Some(p) = q.presence_penalty { smp.presence = p; }
    if let Some(f) = q.frequency_penalty { smp.frequency = f; }
    if let Some(r) = q.repeat_penalty { smp.repeat = r; }
    if let Some(n) = q.penalty_last_n { smp.last_n = n; }
    if let Some(d) = q.dry_multiplier { smp.dry_mult = d; }
    if let Some(d) = q.dry_base { smp.dry_base = d; }
    if let Some(d) = q.dry_allowed_length { smp.dry_allowed = d; }
    if smp.dry_mult > 0.0 { smp.dry_breakers = crate::ops::dry_breakers(tok, name); }
    smp.rng = crate::ops::seed(q.seed.or(seed));
    smp.limit = crate::grammar::Constraint::new(q, tok)?;
    Ok(smp)
}

/// Loading the GGUF can reclaim the server's own code and shared libraries.
/// Prefault readable image segments before advertising readiness. Exclude
/// device mappings, GGUFs and anonymous memory. Include private driver data.
#[cfg(target_os = "linux")]
fn warm_runtime() -> Result<()> {
    let maps = std::fs::read_to_string("/proc/self/maps")?;
    let exe = std::fs::read_link("/proc/self/exe")?;
    let mut total = 0usize;
    for line in maps.lines() {
        let mut fields = line.split_whitespace();
        let Some(range) = fields.next() else { continue };
        if !matches!(fields.next(), Some("r-xp" | "r--p" | "rw-p")) { continue; }
        let Some(path) = fields.nth(3) else { continue };
        if std::path::Path::new(path) != exe && !path.starts_with("/usr/lib/") { continue; }
        let Some((a, b)) = range.split_once('-') else { continue };
        let start = usize::from_str_radix(a, 16)?;
        let len = usize::from_str_radix(b, 16)? - start;
        unsafe extern "C" {
            fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        // SAFETY: mlock is limited by RLIMIT_MEMLOCK. If unavailable, fall
        // back to MADV_POPULATE_READ (22), which only requests read faults.
        // The kernel validates each range, no userspace pointer dereference.
        if crate::weights::mlock(start, len) == 0 || unsafe { madvise(start as *mut _, len, 22) == 0 } {
            total += len;
        }
    }
    crate::say!("NemoChonk: prefaulted {} MiB of runtime mappings", total >> 20);
    Ok(())
}

/// The chat of `rustingstrata serve` for NemoChonk Nano (see `serve::Own`): one request at a time, JSON or SSE, the
/// request's sampling over the server's `smp`, `thinking_budget` over `budget`. The text between `[THINK]` and
/// `[/THINK]` arrives as `reasoning_content`, `[TOOL_CALLS]` as `tool_calls`. Text continuations require an exact
/// token prefix, either the current state or the last saved tool prompt boundary. Image rows must also match throughout the reused prefix.
pub fn serve<'a>(g: &'a Gguf, tok: &'a Tokenizer, name: &'a str, smp: Sampler, seed: Option<u64>, budget: usize, think_default: bool, mmproj: Option<std::path::PathBuf>, mtp: Option<std::path::PathBuf>) -> Result<crate::serve::Own<'a>> {
    use serde_json::json;
    gpu_defaults();
    let mut m = NemoModel::new(g)?;
    if let Some(p) = &mmproj {
        if std::env::var("STRATA_NEMO_VISION_VK").as_deref() == Ok("1") {
            crate::vision::use_gpu(Some("vulkan".into()), 0, 0);
        }
        let vp = crate::vision::VisionProjector::open(p)?;
        crate::vision::mmproj::validate_projection(vp.cfg(), m.cfg.n_embd)?;
        m.set_vision(Some(vp));
    }
    if let Some(p) = mtp.as_ref().filter(|_| std::env::var_os("STRATA_NEMO_NOMTP").is_none()
        && std::env::var_os("STRATA_NEMO_NOSPEC").is_none()) {
        crate::say!("NemoChonk MTP loading {}", p.display());
        // The draft head lives for the whole server: its GGUF is leaked for the model's lifetime.
        let g_mtp: &'static Gguf = Box::leak(Box::new(Gguf::open(p)?));
        m.load_mtp(g_mtp)?;
    }
    crate::serve::warm_up(tok, |ids| { m.prefill(ids); m.reset(); })?;
    #[cfg(target_os = "linux")]
    if std::env::var("STRATA_NEMO_SPLIT").as_deref() == Ok("1") {
        m.split_residency(g)?;
        if let Some(mut vp) = m.take_vision() {
            vp.model.g.keep_nemo_vision()?;
            m.set_vision(Some(vp));
        }
        warm_runtime()?;
    }
    if std::env::var_os("STRATA_NEMO_WARM_EXPERTS").is_some() { m.warm_experts(); }
    let max_ctx = m.cfg.n_ctx;
    // numbers the call ids of a request, so they differ across the turns of a conversation
    let turns = std::env::var("STRATA_NEMO_TURNS").as_deref() == Ok("1");
    // Per-loaded-model LRU. Compare source bytes, never URLs or placeholder IDs.
    let budget_mib = std::env::var("STRATA_NEMO_IMAGE_CACHE_MIB").ok()
        .and_then(|s| s.parse::<usize>().ok()).unwrap_or(if turns { 512 } else { 0 });
    let image_budget = budget_mib.saturating_mul(1 << 20);
    let mut images = std::collections::VecDeque::<(Vec<u8>, std::sync::Arc<Vec<Vec<f32>>>, usize)>::new();
    let mut used = 0usize;
    let mut boundary = None;
    let mut seq = 0u64;
    Ok(Box::new(move |c: &mut std::net::TcpStream, q: &crate::serve::ChatRequest| {
        let mut smp = request_sampler(&smp, q, tok, name, seed)?;
        let mut steer = Steer::for_request(tok, q, budget)?;
        let text = render(&q.messages, &q.tools, effort(q.think.or(Some(think_default)), q.reasoning_effort.as_deref()))?;
        steer.think_open = continues_thinking(&q.messages);
        seq += 1;
        let mut ids = tok.encode(&text).ok().filter(|i| !i.is_empty()).context("cannot encode prompt")?;
        let all_images: Vec<String> = q.messages.iter().flat_map(|m| m.images.iter().cloned()).collect();
        // [IMG] ids encode layout, not pixel content. Never reuse an image
        // prefix by token equality, or apply old image rows to a text prompt.
        let mut embeds = std::collections::BTreeMap::new();
        if !all_images.is_empty() {
            // Pixtral layout (mistral_common / ncx): per merged grid row, grid_w x [IMG] then [IMG_BREAK];
            // the last row's break is [IMG_END]. The [IMG] positions take the encoder rows as embeddings.
            const IMG: u32 = 10;
            const IMG_BREAK: u32 = 12;
            const IMG_END: u32 = 13;
            let mut at = 0usize;
            for src in &all_images {
                let pos = ids[at..].iter().position(|&t| t == IMG).map(|i| at + i)
                    .context("image placeholder [IMG] not found in the rendered prompt")?;
                let seg_len = {
                    let vp = m.vision().context("images need a vision projector (--mmproj)")?;
                    let bytes = crate::vision::image::load_bytes(src)?;
                    let (iw, ih) = crate::vision::image::dimensions_from_bytes(&bytes)?;
                    let (gw, gh) = vp.count_tokens(iw, ih)?;
                    let start = std::time::Instant::now();
                    let hit = images.iter().position(|entry| entry.0 == bytes);
                    let rows = if let Some(i) = hit {
                        let entry = images.remove(i).unwrap();
                        let rows = entry.1.clone();
                        images.push_back(entry);
                        rows
                    } else {
                        let img = crate::vision::image::decode_bytes(&bytes)?;
                        let pre = vp.preprocess(&img)?;
                        let rows = std::sync::Arc::new(vp.encode(&pre)?);
                        ensure!(rows.len() == gw * gh, "vision encoder returned {} rows, expected {gw}x{gh}", rows.len());
                        let size = bytes.capacity() + rows.capacity() * std::mem::size_of::<Vec<f32>>()
                            + rows.iter().map(|r| r.capacity() * 4).sum::<usize>();
                        if size <= image_budget {
                            while used > image_budget - size {
                                used -= images.pop_front().unwrap().2;
                            }
                            images.push_back((bytes, rows.clone(), size));
                            used += size;
                        }
                        rows
                    };
                    crate::say!("Nemo vision {}x{} {} rows cache={} {:.1} ms", iw, ih, rows.len(),
                        if hit.is_some() { "hit" } else { "miss" }, start.elapsed().as_secs_f64()*1000.);
                    let mut seg: Vec<u32> = Vec::with_capacity(gh * (gw + 1));
                    for r in 0..gh {
                        for k in 0..gw { embeds.insert(pos + seg.len(), rows[r * gw + k].clone()); seg.push(IMG); }
                        seg.push(if r + 1 < gh { IMG_BREAK } else { IMG_END });
                    }
                    ids.splice(pos..pos + 1, seg.iter().copied());
                    seg.len()
                };
                at = pos + seg_len;
            }
        }
        ensure!(ids.len() < max_ctx, "{}", crate::serve::too_long(ids.len(), max_ctx));
        let t = std::time::Instant::now();
        // The recurrent state cannot be rewound to an arbitrary common prefix.
        // Validate image positions and projected values at each available checkpoint.
        let eligible = turns || (embeds.is_empty() && !m.has_image_embeds());
        let previous = boundary.take();
        let keep = if eligible && m.toks.len() < ids.len() && ids.starts_with(&m.toks)
            && m.image_prefix_matches(&embeds, m.toks.len()) {
            m.toks.len()
        } else if eligible {
            m.reuse_boundary(&ids, previous.filter(|(n, _)| m.image_prefix_matches(&embeds, *n)))
        } else {
            0
        };
        if keep == 0 { m.reset(); }
        m.set_image_embeds(embeds);
        if q.stream && !q.head_sent { let _ = write!(c, "{}", crate::serve::sse_head(c)); }
        let logits = crate::serve::alive(c, q.stream, || m.prefill(&ids[keep..]));
        if turns { boundary = m.turn_boundary(); }
        let prefill_s = t.elapsed().as_secs_f64();
        let n = q.max_tokens.unwrap_or(usize::MAX).min(max_ctx - ids.len());
        let chunk = |d: serde_json::Value, fin: Option<&str>| json!({"object": "chat.completion.chunk", "model": name, "choices": [{"index": 0, "delta": d, "finish_reason": fin}]});
        let mut hold = crate::chat::Hold::new(false, q.stop.clone());
        let mut alive = std::time::Instant::now();
        let tools = q.tool_calls && !q.tools.is_empty();
        let mut streams = Vec::<CallStream>::new();
        let (mut reasoning, mut bodies) = (String::new(), Vec::<String>::new());
        let (out, stopped) = decode(&mut m, tok, &mut smp, &mut steer, logits, n, |p, s| match p {
            Part::Think => {
                reasoning += s;
                !q.stream || write!(c, "data: {}\n\n", chunk(json!({"reasoning_content": s}), None)).is_ok()
            }
            Part::Call => {
                if s.is_empty() {
                    bodies.push(String::new());
                    if q.stream && tools && (q.parallel_tool_calls || bodies.len() == 1) {
                        streams.push(CallStream::default());
                    }
                } else {
                    let k = bodies.len() - 1;
                    bodies[k] += s;
                    if let Some(stream) = streams.get_mut(k)
                        && let Some(delta) = stream.delta(seq, k, &bodies[k], &q.tools) {
                        return write!(c, "data: {}\n\n", chunk(json!({"tool_calls": [delta]}), None)).is_ok();
                    }
                }
                !q.stream || crate::serve::held(c, &mut alive)
            }
            Part::Text => {
                let t = hold.push(s);
                (!q.stream || if t.is_empty() { crate::serve::held(c, &mut alive) } else { write!(c, "data: {}\n\n", chunk(json!({"content": t}), None)).is_ok() }) && !hold.stopped
            }
        });
        if std::env::var_os("STRATA_NEMO_TOKEN_TRACE").is_some() && seq <= 6 {
            eprintln!("TOKEN_IDS {stopped} {out:?}");
        }
        let calls = if tools { parse_calls(&bodies, &q.tools, q.parallel_tool_calls) } else { None };
        // calls that do not parse (or were not asked for) stay in the answer as the model wrote them
        let mut tail = String::new();
        if calls.is_none() && !bodies.is_empty() { tail += hold.push(&bodies.iter().map(|b| format!("{CALLS}{b}")).collect::<String>()); }
        tail += hold.rest();
        let done = if calls.is_some() { "tool_calls" } else if stopped || hold.stopped { "stop" } else { "length" };
        let calls_json = |calls: &[(String, String)], stream: bool| -> Vec<serde_json::Value> {
            calls.iter().enumerate().map(|(k, (f, a))| {
                if stream && streams[k].sent > 0 {
                    return json!({"index": k, "function": {"arguments": &a[streams[k].sent..]}});
                }
                let mut c = json!({"id": format!("call_{seq}_{k}"), "type": "function", "function": {"name": f, "arguments": a}});
                if stream { c["index"] = k.into(); }
                c
            }).collect()
        };
        let d = crate::serve::Done { prompt: ids.len(), cached: keep, completion: out.len(), prefill_s, finish: done, drafts: None };
        let timings = d.timings(t);
        let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": out.len(), "total_tokens": ids.len() + out.len(), "prompt_tokens_details": {"cached_tokens": keep}});
        if q.stream {
            if !tail.is_empty() { let _ = write!(c, "data: {}\n\n", chunk(json!({"content": tail}), None)); }
            if let Some(x) = &calls { let _ = write!(c, "data: {}\n\n", chunk(json!({"tool_calls": calls_json(x, true)}), None)); }
            let mut last = chunk(json!({}), Some(done));
            last["usage"] = usage.clone();
            last["timings"] = timings;
            let _ = write!(c, "data: {last}\n\n");
            if q.include_usage { let _ = write!(c, "data: {}\n\n", json!({"object": "chat.completion.chunk", "model": name, "choices": [], "usage": usage})); }
            let _ = write!(c, "data: [DONE]\n\n");
        } else {
            // the whitespace before a call is not part of the answer; a text-only reply stays as written
            let content = if calls.is_some() { hold.text.trim_end() } else { hold.text.as_str() };
            let mut message = json!({"role": "assistant", "content": if content.is_empty() && calls.is_some() { None } else { Some(content) }});
            if let Some(x) = &calls { message["tool_calls"] = calls_json(x, false).into(); }
            if !reasoning.is_empty() { message["reasoning_content"] = reasoning.into(); }
            let b = json!({"object": "chat.completion", "model": name, "choices": [{"index": 0, "message": message, "finish_reason": done}], "usage": usage, "timings": timings});
            crate::serve::send(c, "200 OK", "application/json", &b.to_string());
        }
        Ok(d)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    // The strings below come from rendering the GGUF's `tokenizer.chat_template` with jinja2
    // (`bos_token` `<s>`, `eos_token` `</s>`).
    #[test]
    fn template_matches_the_gguf() {
        let m = |r: &str, c: &str| Msg::new(r, c);
        let r = |msgs: &[Msg], e: &str| render(msgs, &[], e).unwrap();
        assert_eq!(r(&[m("user", "hi")], "low"),
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]hi[/INST]");
        assert_eq!(r(&[m("system", "S"), m("user", "hi")], "low"),
            "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]hi[/INST]");
        assert_eq!(r(&[m("system", "S"), m("user", "q"), m("assistant", "a"), m("user", "q2")], "low"),
            "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]q[/INST]a</s>[INST]q2[/INST]");
        for e in ["low", "high", "max"] {
            assert_eq!(r(&[m("user", "hi")], e), format!("<s>[MODEL_SETTINGS]{{\"reasoning_effort\": \"{e}\"}}[/MODEL_SETTINGS][INST]hi[/INST]"));
        }
        // The template raises on any other level (`effort` maps the API's levels first).
        for e in ["medium", "none", "xhigh", ""] {
            assert!(render(&[m("user", "hi")], &[], e).is_err(), "{e:?}");
        }
        assert!(render(&[m("user", "a"), m("system", "b")], &[], "low").is_err());
        let mut img = m("user", "a");
        img.images.push("x".into());
        assert!(render(&[img], &[], "low").is_ok());
    }

    #[test]
    fn effort_levels() {
        assert_eq!(effort(None, None), "high");
        assert_eq!(effort(Some(false), None), "low");
        assert_eq!(effort(Some(true), None), "high");
        assert_eq!(effort(Some(true), Some("max")), "max");
        assert_eq!(effort(Some(false), Some("max")), "low");
        assert_eq!(effort(None, Some("LOW")), "low");
        assert_eq!(effort(Some(true), Some("medium")), "high");
        assert_eq!(effort(None, Some("none")), "low");
        assert_eq!(effort(None, Some("xhigh")), "max");
        assert_eq!(effort(None, Some("0.1")), "low");
        assert_eq!(effort(None, Some("0.5")), "high");
        assert_eq!(effort(None, Some("0.9")), "max");
        assert_eq!(effort(None, Some("foo")), "high");
    }

    /// The full tekken vocabulary: the GGUF of `STRATA_TEST_TEKKEN_GGUF`, else the IQ2_M one in `~/models`; None (and a
    /// line saying the test was skipped) when it is not on this machine.
    fn tekken_full(test: &str) -> Option<Tokenizer> {
        let path = std::env::var_os("STRATA_TEST_TEKKEN_GGUF").map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("models/NemoChonk-Nano-IQ2_M/NemoChonk-Nano-IQ2_M.gguf"));
        if !path.exists() {
            // Past the test harness's capture, so a plain `cargo test` shows it.
            let _ = writeln!(std::io::stderr(), "SKIPPED {test}: needs the full tekken vocabulary, {} not found (set STRATA_TEST_TEKKEN_GGUF to a NemoChonk Nano GGUF)", path.display());
            return None;
        }
        Some(Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap())
    }

    /// The tokenizer for the tests: `tests/fixtures/tekken-tokenizer.gguf` (`tools/gen_tekken_fixture.py`), the control
    /// tokens at their real ids and the ordinary ones the tests' strings need; `STRATA_TEST_TEKKEN_GGUF` names a full
    /// GGUF to run them with instead.
    pub(super) fn tekken() -> Tokenizer {
        let path = std::env::var_os("STRATA_TEST_TEKKEN_GGUF").map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tekken-tokenizer.gguf"));
        Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap()
    }

    /// The fixture splits the tests' strings into the same pieces as the full vocabulary (its ordinary ids differ).
    #[test]
    fn fixture_tokenizes_as_the_full_vocabulary() {
        let fix = Tokenizer::from_gguf(&Gguf::open(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tekken-tokenizer.gguf")).unwrap()).unwrap();
        for t in [THINK, THINK_END, "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[MODEL_SETTINGS]"] {
            assert!(fix.token_id(t).is_some_and(|id| id < 1000), "{t}");
        }
        let Some(full) = tekken_full("fixture_tokenizes_as_the_full_vocabulary") else { return };
        let pieces = |tok: &Tokenizer, s: &str| tok.encode(s).unwrap().iter().map(|&t| tok.decode(&[t]).unwrap()).collect::<Vec<_>>();
        let rendered = render(&[Msg::new("system", "S"), Msg::new("user", "q"), Msg::new("assistant", "a"), Msg::new("user", "q2")], &[], "low").unwrap();
        for s in ["[THINK]Der Nutzer fragt: 2+2 😀[/THINK]\nDas ist 4.", "plain answer", "a [THINK]b", " a b c d e f", &rendered] {
            assert_eq!(pieces(&fix, s), pieces(&full, s), "{s:?}");
            assert_eq!(fix.encode(s).unwrap().iter().filter(|&&t| t < 1000).collect::<Vec<_>>(), full.encode(s).unwrap().iter().filter(|&&t| t < 1000).collect::<Vec<_>>());
        }
    }

    /// The parts of a reply's tokens in order, a new entry at each part change.
    fn split(tok: &Tokenizer, text: &str) -> Vec<(Part, String)> {
        let mut got: Vec<(Part, String)> = vec![];
        let mut parts = Parts::new(tok);
        for t in tok.encode(text).unwrap() {
            parts.push(tok, t, &mut |p, s| {
                match got.last_mut() { Some((q, x)) if *q == p && !s.is_empty() => *x += s, _ => got.push((p, s.to_string())) }
                true
            });
        }
        got
    }

    #[test]
    fn reasoning_is_split_from_the_answer() {
        let tok = tekken();
        assert_eq!(split(&tok, "[THINK]Der Nutzer fragt: 2+2 😀[/THINK]\nDas ist 4."), [(Part::Think, "Der Nutzer fragt: 2+2 😀".into()), (Part::Text, "Das ist 4.".into())]);
        assert_eq!(split(&tok, "plain answer"), [(Part::Text, "plain answer".into())]);
        // [THINK] later than the first token is text
        assert_eq!(split(&tok, "a [THINK]b"), [(Part::Text, "a [THINK]b".into())]);
    }

    fn msgs(j: &str) -> Vec<Msg> {
        match serde_json::from_str::<Json>(j).unwrap() { Json::Arr(a) => a.iter().map(|m| Msg::from_json(m).unwrap()).collect(), _ => unreachable!() }
    }
    fn tools(j: &str) -> Vec<Json> {
        match serde_json::from_str::<Json>(j).unwrap() { Json::Arr(a) => a.iter().map(|t| crate::chat::tool_def(t).unwrap()).collect(), _ => unreachable!() }
    }

    /// The prompts of llama-server's `/apply-template` (`--jinja`, the GGUF's template, its Ministral 3 handler) for the
    /// same messages, with the BOS it adds when it tokenizes.
    #[test]
    fn template_matches_llama_cpp() {
        assert_eq!(render(&msgs(r#"[{"role":"user","content":"Hallo, wie geht's?"}]"#), &[], "high").unwrap(),
            r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hallo, wie geht's?[/INST]"#);
        let m = msgs(r#"[{"role":"system","content":"S"},{"role":"user","content":"q1"},{"role":"assistant","content":"a1","reasoning_content":"r1"},{"role":"user","content":"q2"},{"role":"assistant","content":"a2"},{"role":"user","content":"q3"}]"#);
        assert_eq!(render(&m, &[], "max").unwrap(),
            r#"<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]q1[/INST][THINK]r1[/THINK]a1</s>[INST]q2[/INST]a2</s>[INST]q3[/INST]"#);
        let m = msgs(r#"[{"role":"user","content":"Wetter in Berlin?"},{"role":"assistant","content":"","reasoning_content":"need tool","tool_calls":[{"id":"call_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Berlin\", \"days\": 2}"}}]},{"role":"tool","tool_call_id":"call_0","content":"sonnig, 5 Grad"},{"role":"assistant","content":"Sonnig, 5 Grad."},{"role":"user","content":"und morgen?"}]"#);
        let t = tools(r#"[{"type":"function","function":{"name":"get_weather","description":"Weather <now> & 'later' für Städte","parameters":{"type":"object","properties":{"city":{"type":"string","description":"City"},"days":{"type":"integer","minimum":1,"default":1}},"required":["city"]}}},{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}]"#);
        assert_eq!(render(&m, &t, "high").unwrap(), r#"<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "description": "Weather <now> & 'later' für Städte", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City"}, "days": {"type": "integer", "minimum": 1, "default": 1}}, "required": ["city"]}}}, {"type": "function", "function": {"name": "ping", "description": "", "parameters": {"type": "object", "properties": {}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Wetter in Berlin?[/INST][THINK]need tool[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Berlin", "days": 2}</s>[TOOL_RESULTS]sonnig, 5 Grad[/TOOL_RESULTS]Sonnig, 5 Grad.</s>[INST]und morgen?[/INST]"#);
        let m = msgs(r#"[{"role":"user","content":"a"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"x\":1,\"y\":[1.5,\"z\"]}"}},{"id":"c2","type":"function","function":{"name":"g","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c1","content":"r1"},{"role":"tool","tool_call_id":"c2","content":"r2"}]"#);
        let t = tools(r#"[{"type":"function","function":{"name":"f","description":"F","parameters":{"type":"object","properties":{"x":{"type":"number"}}}}},{"type":"function","function":{"name":"g","description":"G","parameters":{}}}]"#);
        assert_eq!(render(&m, &t, "high").unwrap(), r#"<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "F", "parameters": {"type": "object", "properties": {"x": {"type": "number"}}}}}, {"type": "function", "function": {"name": "g", "description": "G", "parameters": {}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]a[/INST][TOOL_CALLS]f[ARGS]{"x": 1, "y": [1.5, "z"]}[TOOL_CALLS]g[ARGS]{}</s>[TOOL_RESULTS]r1[/TOOL_RESULTS][TOOL_RESULTS]r2[/TOOL_RESULTS]"#);
        // an empty reasoning_content adds no thinking block
        let m = msgs(r#"[{"role":"system","content":"Ä <x> & \"q\""},{"role":"user","content":"hi"},{"role":"assistant","content":"ok","reasoning_content":""},{"role":"user","content":"again"}]"#);
        assert_eq!(render(&m, &[], "high").unwrap(), r#"<s>[SYSTEM_PROMPT]Ä <x> & "q"[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]hi[/INST]ok</s>[INST]again[/INST]"#);
        // an earlier answer with reasoning and no text keeps its thinking block (llama.cpp)
        let m = msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":"","reasoning_content":"r"},{"role":"user","content":"q2"}]"#);
        assert!(render(&m, &[], "high").unwrap().ends_with("[INST]q[/INST][THINK]r[/THINK]</s>[INST]q2[/INST]"));
        assert!(render(&msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":""},{"role":"user","content":"q2"}]"#), &[], "high").is_err());
        // an assistant message last is continued: its reasoning alone stays open, with text the block is closed
        let m = msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":"","reasoning_content":"r"}]"#);
        assert!(render(&m, &[], "high").unwrap().ends_with("[INST]q[/INST][THINK]r") && continues_thinking(&m));
        let m = msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":"a","reasoning_content":"r"}]"#);
        assert!(render(&m, &[], "high").unwrap().ends_with("[INST]q[/INST][THINK]r[/THINK]a") && !continues_thinking(&m));
        let m = msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":"a"}]"#);
        assert!(render(&m, &[], "high").unwrap().ends_with("[INST]q[/INST][THINK][/THINK]a"));
        // the calls of a Msg built in code
        let mut a = Msg::new("assistant", "");
        a.calls = vec![crate::chat::Call { name: "f".into(), args: serde_json::from_str("{}").unwrap() }];
        assert!(render(&[Msg::new("user", "u"), a], &[], "high").unwrap().ends_with("[INST]u[/INST][TOOL_CALLS]f[ARGS]{}</s>"));
    }

    /// Content given as a list of parts: the template joins their texts without a separator (llama-server
    /// `/apply-template` on the same messages); the prompt's tokens (its `/tokenize` of that prompt with the BOS: 80).
    #[test]
    fn parts_and_count() {
        let body = r#"{"messages":[{"role":"system","content":[{"type":"text","text":"Sei kurz."},{"type":"text","text":" Antworte auf Deutsch."}]},{"role":"user","content":[{"type":"text","text":"Wie spät"},{"type":"text","text":" ist es?"}]}],"tools":[{"type":"function","function":{"name":"clock","description":"Uhrzeit","parameters":{"type":"object","properties":{"tz":{"type":"string"}}}}}]}"#;
        let q = crate::serve::chat_request(body.as_bytes()).unwrap();
        assert_eq!(render(&q.messages, &q.tools, "high").unwrap(), r#"<s>[SYSTEM_PROMPT]Sei kurz. Antworte auf Deutsch.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"type": "function", "function": {"name": "clock", "description": "Uhrzeit", "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Wie spät ist es?[/INST]"#);
        let m = msgs(r#"[{"role":"user","content":"a"},{"role":"assistant","content":[{"type":"text","text":"x"},{"type":"text","text":"y"}]},{"role":"user","content":"q"}]"#);
        assert!(render(&m, &[], "high").unwrap().ends_with("[INST]a[/INST]xy</s>[INST]q[/INST]"));
        let tok = tekken();
        assert_eq!(tok.encode(&render(&q.messages, &q.tools, "high").unwrap()).unwrap().len(), 80);
    }

    #[test]
    fn tool_call_parts() {
        let tok = tekken();
        let r = split(&tok, r#"[THINK]need weather[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "München"}[TOOL_CALLS]ping[ARGS]{}"#);
        assert_eq!(r, [(Part::Think, "need weather".into()), (Part::Call, r#"get_weather[ARGS]{"city": "München"}"#.into()), (Part::Call, "ping[ARGS]{}".into())]);
        let bodies: Vec<String> = r[1..].iter().map(|x| x.1.clone()).collect();
        assert_eq!(parse_calls(&bodies, &[], true), Some(vec![("get_weather".into(), r#"{"city": "München"}"#.into()), ("ping".into(), "{}".into())]));
        // [TOOL_CALLS] also ends the reasoning
        assert_eq!(split(&tok, "[THINK]r[TOOL_CALLS]f[ARGS]{}"), [(Part::Think, "r".into()), (Part::Call, "f[ARGS]{}".into())]);
    }

    #[test]
    fn native_argument_deltas_preserve_raw_json() {
        let tools = tools(r#"[{"type":"function","function":{"name":"write","parameters":{}}}]"#);
        let args = r#"{"path":"a","content":"first\n\"} München \\ \u2603 [ARGS] second","extra":[{"n":1.0}] }"#;
        let mut stream = CallStream::default();
        let mut body = String::new();
        let mut received = String::new();
        let mut started = false;
        // Split even the marker and escape sequences across callbacks.
        for ch in format!(" write [ARGS]  {args}  ").chars() {
            body.push(ch);
            if let Some(delta) = stream.delta(7, 1, &body, &tools) {
                assert_eq!(delta["index"], 1);
                if !started {
                    assert_eq!(delta["id"], "call_7_1");
                    assert_eq!(delta["type"], "function");
                    assert_eq!(delta["function"]["name"], "write");
                    started = true;
                } else {
                    assert!(delta.get("id").is_none() && delta["function"].get("name").is_none());
                }
                received += delta["function"]["arguments"].as_str().unwrap();
            }
            if body.ends_with("first") || body.ends_with("München") {
                assert!(received.ends_with(if ch == 't' { "first" } else { "München" }));
                assert!(parse_calls(&[body.clone()], &tools, true).is_none());
            }
        }
        let calls = parse_calls(&[body], &tools, true).unwrap();
        assert_eq!(received, &args[..args.len() - 1]);
        received += &calls[0].1[stream.sent..];
        assert_eq!(received, args);
    }

    #[test]
    fn native_invalid_calls_never_complete_in_stream() {
        let tools = tools(r#"[{"type":"function","function":{"name":"edit","parameters":{}}}]"#);
        for body in ["unknown[ARGS]{}", "edit[ARGS][]", "edit[AR"] {
            assert!(CallStream::default().delta(1, 0, body, &tools).is_none());
        }
        for body in [r#"edit[ARGS]{"text":"unfinished"#, "edit[ARGS]{} trailing", "edit[ARGS]{bad}"] {
            let delta = CallStream::default().delta(1, 0, body, &tools).unwrap();
            let sent = delta["function"]["arguments"].as_str().unwrap();
            assert!(serde_json::from_str::<serde_json::Value>(sent).is_err());
            assert!(parse_calls(&[body.into()], &tools, true).is_none());
        }
    }

    #[test]
    fn tool_calls_parse() {
        let b = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let tools = tools(r#"[{"type":"function","function":{"name":"get_weather","parameters":{}}},{"type":"function","function":{"name":"g","parameters":{}}}]"#);
        assert_eq!(parse_calls(&b(&[r#"get_weather[ARGS]{"city": "Berlin"}"#]), &tools, true), Some(vec![("get_weather".into(), r#"{"city": "Berlin"}"#.into())]));
        // a [TOOL_CALLS] inside a string is text: the calls are split at the token, not here
        assert_eq!(parse_calls(&b(&[r#"get_weather[ARGS]{"city": "[TOOL_CALLS]x"} "#, "g[ARGS]{}"]), &tools, true),
            Some(vec![("get_weather".into(), r#"{"city": "[TOOL_CALLS]x"}"#.into()), ("g".into(), "{}".into())]));
        assert_eq!(parse_calls(&b(&["get_weather[ARGS]{}", "g[ARGS]{}"]), &tools, false), Some(vec![("get_weather".into(), "{}".into())]));
        assert_eq!(parse_calls(&b(&[r#"get_weather[ARGS]{"x": "#]), &tools, true), None);
        assert_eq!(parse_calls(&b(&["get_weather[ARGS][1, 2]"]), &tools, true), None);
        assert_eq!(parse_calls(&b(&["unknown[ARGS]{}"]), &tools, true), None);
        assert_eq!(parse_calls(&b(&["[ARGS]{}"]), &tools, true), None);
        assert_eq!(parse_calls(&b(&["get_weather{}"]), &tools, true), None);
        assert_eq!(parse_calls(&[], &tools, true), None);
    }

    /// `decode`'s forcing without a model: the "model" prefers `script[i]` at step i (logit 10, the rest 0).
    fn steered(tok: &Tokenizer, steer: &mut Steer, smp: &mut Sampler, script: &[u32]) -> Vec<u32> {
        let mut parts = Parts::new(tok);
        if steer.think_open { (parts.part, parts.first) = (Part::Think, false); }
        let mut out = vec![];
        for (i, &want) in script.iter().enumerate() {
            let mut logits = vec![0f32; tok.vocab_size()];
            logits[want as usize] = 10.0;
            let t = match steer.next(i, parts.part, &mut logits) {
                Some(t) => { smp.note(t as usize); t }
                None => smp.pick(&logits).unwrap() as u32,
            };
            out.push(t);
            let was = parts.part;
            parts.push(tok, t, &mut |_, _| true);
            steer.took(t, was, parts.part, smp);
        }
        out
    }

    #[test]
    fn budget_and_tool_choice() {
        let tok = tekken();
        let id = |t: &str| tok.token_id(t).unwrap();
        let (think, end, calls, args, eos) = (id(THINK), id(THINK_END), id(CALLS), id(ARGS), 2);
        let words = tok.encode(" a b c d e f").unwrap();
        // the budget: three reasoning tokens, then [/THINK] forced and the answer goes on
        let script: Vec<u32> = [think].into_iter().chain(words.iter().copied()).collect();
        let out = steered(&tok, &mut Steer::new(&tok, 3), &mut Sampler::greedy(), &script);
        assert_eq!(out[..5], [think, words[0], words[1], words[2], end]);
        assert_eq!(out[5..], script[5..]);
        let req = |extra: &str| crate::serve::chat_request(format!(r#"{{"messages":[{{"role":"user","content":"x"}}],"tools":[{{"type":"function","function":{{"name":"get_weather","parameters":{{"type":"object","properties":{{"city":{{"type":"string"}}}},"required":["city"]}}}}}},{{"type":"function","function":{{"name":"ping","parameters":{{}}}}}}]{extra}}}"#).as_bytes()).unwrap();
        // a named function: after the think block its call starts, EOS held off before
        let q = req(r#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#);
        let mut smp = Sampler::greedy();
        let mut st = Steer::for_request(&tok, &q, 0).unwrap();
        let script: Vec<u32> = [think, words[0], eos, end].into_iter().chain(std::iter::repeat_n(words[1], 8)).collect();
        let out = steered(&tok, &mut st, &mut smp, &script);
        let name = tok.encode("get_weather").unwrap();
        assert_eq!(out[..2], [think, words[0]]);
        assert_ne!(out[2], eos, "EOS before the forced call");
        let at = out.iter().position(|&t| t == calls).expect("a call");
        assert_eq!(out[at + 1..at + 1 + name.len()], name[..]);
        assert_eq!(out[at + 1 + name.len()], args);
        // the arguments follow the function's schema: the grammar is in place, and a word is not a JSON object
        assert!(smp.limit.is_some());
        let mut st = Steer::for_request(&tok, &q, 0).unwrap();
        let mut smp = Sampler::greedy();
        let script: Vec<u32> = [words[0]].into_iter().chain(std::iter::repeat_n(words[1], 3 + name.len())).collect();
        let out = steered(&tok, &mut st, &mut smp, &script);
        assert_eq!(out[0], calls, "no think block: the call starts at once");
        assert_ne!(*out.last().unwrap(), words[1], "the grammar refuses a word as arguments");
        assert!(tok.decode(&out[1 + name.len() + 1..]).unwrap().trim_start().starts_with("{"));
        // "required": [TOOL_CALLS] forced, the name is the model's
        let q = req(r#","tool_choice":"required""#);
        let out = steered(&tok, &mut Steer::for_request(&tok, &q, 0).unwrap(), &mut Sampler::greedy(), &[words[0], words[1]]);
        assert_eq!(out, [calls, words[1]]);
        // "none": the model cannot start a call; "auto": it may
        let q = req(r#","tool_choice":"none""#);
        assert_ne!(steered(&tok, &mut Steer::for_request(&tok, &q, 0).unwrap(), &mut Sampler::greedy(), &[calls])[0], calls);
        let q = req("");
        assert_eq!(steered(&tok, &mut Steer::for_request(&tok, &q, 0).unwrap(), &mut Sampler::greedy(), &[calls])[0], calls);
        // a sampler that does not take the argmax at step 0 (here a penalty on [THINK]) still starts the forced call,
        // and the reply does not run on with EOS banned
        let q = req(r#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#);
        let mut smp = Sampler::greedy();
        (smp.presence, smp.hist) = (20.0, vec![think as usize]);
        let script: Vec<u32> = [think].into_iter().chain(std::iter::repeat_n(words[1], 3 + name.len())).collect();
        let out = steered(&tok, &mut Steer::for_request(&tok, &q, 0).unwrap(), &mut smp, &script);
        assert_eq!(out[0], calls, "the sampler's pick at step 0 is the call");
        assert_eq!(out[1..1 + name.len()], name[..]);
        assert_eq!(out[1 + name.len()], args);
        // [TOOL_CALLS] right in the reasoning, without [/THINK]: the named call's name and [ARGS] still follow
        let mut smp = Sampler::greedy();
        let script: Vec<u32> = [think, words[0], calls].into_iter().chain(std::iter::repeat_n(words[1], 3 + name.len())).collect();
        let out = steered(&tok, &mut Steer::for_request(&tok, &q, 0).unwrap(), &mut smp, &script);
        assert_eq!(out[..3], [think, words[0], calls]);
        assert_eq!(out[3..3 + name.len()], name[..]);
        assert_eq!(out[3 + name.len()], args);
        assert!(smp.limit.is_some(), "the arguments' grammar is in place");
        assert_ne!(*out.last().unwrap(), words[1], "the grammar refuses a word as arguments");
        // a continued reasoning: no call before the think block ends
        let mut st = Steer::for_request(&tok, &q, 0).unwrap();
        st.think_open = true;
        let out = steered(&tok, &mut st, &mut Sampler::greedy(), &[words[0], words[1]]);
        assert_eq!(out, [words[0], words[1]]);
        // a name outside the tools is an error
        assert!(Steer::for_request(&tok, &req(r#","tool_choice":{"type":"function","function":{"name":"nope"}}"#), 0).is_err());
    }

    /// A grammar is decided on the first token the sampler takes, not on the argmax: a penalty on the argmax makes
    /// them differ.
    #[test]
    fn grammar_follows_the_sampled_first_token() {
        let tok = tekken();
        let think = tok.token_id(THINK).unwrap();
        let word = tok.encode(" a b c d e f").unwrap()[0];
        let q = crate::serve::chat_request(br#"{"messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_object"}}"#).unwrap();
        let mut logits = vec![0f32; tok.vocab_size()];
        // argmax [THINK], penalised: the sampler takes another token, and the grammar holds for it and from then on
        (logits[think as usize], logits[word as usize]) = (10.0, 5.0);
        let mut smp = request_sampler(&Sampler::greedy(), &q, &tok, "nemochonk", None).unwrap();
        (smp.presence, smp.hist) = (20.0, vec![think as usize]);
        think_or_grammar(&mut smp, &tok, false);
        let t = smp.pick(&logits).unwrap() as u32;
        assert!(t != think && t != word, "the grammar refuses a word as the start of a JSON object");
        assert!(tok.decode(&[t]).unwrap().trim_start().starts_with('{'));
        let c = smp.limit.as_ref().unwrap();
        assert!(!c.waiting() && !c.allows(think));
        // argmax a word, penalised: the sampler takes [THINK], and the grammar waits for [/THINK]
        (logits[think as usize], logits[word as usize]) = (9.0, 10.0);
        let mut smp = request_sampler(&Sampler::greedy(), &q, &tok, "nemochonk", None).unwrap();
        (smp.presence, smp.hist) = (20.0, vec![word as usize]);
        think_or_grammar(&mut smp, &tok, false);
        assert_eq!(smp.pick(&logits).unwrap() as u32, think);
        let c = smp.limit.as_ref().unwrap();
        assert!(c.waiting() && c.allows(word));
    }

    /// As the main engine's server: DRY gets the breaker tokens, and the random state starts from the request's seed,
    /// else the server's, else the clock.
    #[test]
    fn request_sampler_as_the_main_engine() {
        let tok = tekken();
        let req = |extra: &str| crate::serve::chat_request(format!(r#"{{"messages":[{{"role":"user","content":"x"}}]{extra}}}"#).as_bytes()).unwrap();
        let smp = request_sampler(&Sampler::greedy(), &req(r#","dry_multiplier":0.8"#), &tok, "nemochonk-test", None).unwrap();
        let nl = tok.encode("\n").unwrap();
        assert_eq!(smp.dry_breakers.len(), tok.vocab_size());
        assert!(smp.dry_breakers[nl[0] as usize] && !smp.dry_breakers[tok.encode(" a").unwrap()[0] as usize]);
        assert!(request_sampler(&Sampler::greedy(), &req(""), &tok, "nemochonk-test", None).unwrap().dry_breakers.is_empty());
        let rng = |extra: &str, seed: Option<u64>| request_sampler(&Sampler::greedy(), &req(extra), &tok, "nemochonk-test", seed).unwrap().rng;
        assert_ne!(rng("", None), rng("", None), "two requests without a seed draw the same");
        assert_eq!(rng("", Some(5)), rng("", Some(5)));
        assert_eq!(rng(r#","seed":7"#, Some(5)), crate::ops::seed(Some(7)));
    }

    /// The prompt of the GGUF's template tokenizes to what llama.cpp gives (ids from `llama-tokenize --ids`, one BOS
    /// from the `<s>` of the template). Needs the full vocabulary: skipped without it.
    #[test]
    fn rendered_prompt_tokenizes_with_one_bos() {
        let Some(tok) = tekken_full("rendered_prompt_tokenizes_with_one_bos") else { return };
        let text = render(&[Msg::new("system", "You are helpful."), Msg::new("user", "Hi")], &[], "low").unwrap();
        assert_eq!(tok.encode(&text).unwrap(), [1, 17, 8683, 1907, 30469, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 25415, 4]);
    }
}
