//! Vulkan prefill kernels at representative prompt depths. Times include synchronization.
use rusting_strata::{backend::Backend, vulkan::Vk};
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let vk = Vk::new(0)?;
    let g: &dyn Backend = &vk;
    let mut seed = 41_u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as i32 as f32) / 2147483648.0
    };
    let nt = 256;
    let n = 262144;
    let q = g.zeros::<f32>(nt*4096)?;
    let w = g.zeros::<f32>(nt*4)?;
    let k = g.zeros::<u16>(128*n)?;
    let scores = g.zeros::<u32>(16*1024*1024+65538)?;
    let ids = g.zeros::<u32>(nt*2048)?;
    let out = g.zeros::<f32>(nt*4096)?;
    g.put(&(0..nt*4096).map(|_| random()).collect::<Vec<_>>(), &q, 0)?;
    g.put(&(0..nt*4).map(|_| random()).collect::<Vec<_>>(), &w, 0)?;
    g.put(&(0..128*n).map(|_| half::f16::from_f32(random()).to_bits()).collect::<Vec<_>>(), &k, 0)?;
    let time = |name: &str, count: usize, op: &dyn Fn() -> anyhow::Result<()>| -> anyhow::Result<()> {
        op()?;
        g.sync()?;
        let start = Instant::now();
        for _ in 0..10 { op()?; }
        g.sync()?;
        println!("{name}: {:.2} us/token", start.elapsed().as_secs_f64()*1e5/count as f64);
        Ok(())
    };
    for nk in [4096,65536,n] {
        let t = nt.min(16*1024*1024/nk);
        time(&format!("select {nk}"),t,&||g.nemo_select_half(q.addr(),w.addr(),k.addr(),scores.addr(),ids.addr(),t,nk,1.0/512f32.sqrt()))?;
        if nk==4096 {
            time("attend",t,&||g.nemo_attend_half(q.addr(),k.addr(),k.addr()+4096*256*2,ids.addr(),out.addr(),nk-t,t,16,0.0625))?;
            time("dense",t,&||g.nemo_attn_chunk(q.addr(),q.addr(),q.addr(),out.addr(),2048-t,t,16,256,0.0625))?;
        }
    }
    Ok(())
}
