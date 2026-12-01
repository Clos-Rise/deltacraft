//! The chunk light flood on the GPU (`HORIZON_GPU_LIGHT`, a pilot beside the
//! CPU engine): `light.rs` prepares the 48-wide region and its seeds and packs
//! the result, and only its `spread` moves here. The CPU takes the maximum
//! over all paths, so this port has to be exact, not close: the parity tests
//! in `light.rs` compare the two on the same fixtures.
//!
//! Each pass is one Jacobi relaxation over the whole region, ping-ponged
//! between two buffers so a pass never reads what it writes; 15 passes settle
//! the fixed point. A level-15 source lights at most 14 blocks away, each
//! entry losing at least 1, so nothing can still move after 15.
//!
//! The pilot allocates its buffers per region. A buffer pool and one dispatch
//! for a batch of chunks are the next step if the benchmarks pay.
use std::sync::OnceLock;

use bytemuck::cast_slice;
use wgpu::util::DeviceExt;

/// The side of the flood region (`light.rs`'s `W`).
const W: usize = 48;
/// Relaxation passes to the fixed point.
const PASSES: u32 = 15;

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
}

static GPU: OnceLock<Option<Gpu>> = OnceLock::new();

/// `HORIZON_GPU_LIGHT`: on when `1`, `on` or `true`; the CPU engine otherwise.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("HORIZON_GPU_LIGHT").as_deref(),
            Ok("1" | "on" | "true")
        )
    })
}

/// Whether a device is installed and the pipeline rests on it.
pub(crate) fn available() -> bool {
    GPU.get().is_some_and(Option::is_some)
}

/// Offers the renderer's device: the first renderer wins, and a reloaded one
/// keeps the same device anyway. A driver that rejects the kernel is logged
/// once and leaves the CPU engine in place.
pub(crate) fn install(device: &wgpu::Device, queue: &wgpu::Queue) {
    GPU.get_or_init(|| {
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Light flood"),
            source: wgpu::ShaderSource::Wgsl(include_str!("light_gpu.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Light flood"),
            layout: None,
            module: &module,
            entry_point: Some("relax"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(e) =
            pollster::block_on(internal.pop()).or(pollster::block_on(validation.pop()))
        {
            log::warn!("the GPU light flood is not used: {e}");
            return None;
        }
        Some(Gpu {
            device: device.clone(),
            queue: queue.clone(),
            pipeline,
        })
    });
}

/// `spread` for the region `light.rs` prepared: writes the fixed point of
/// `sky` and `block` in place. False when no device is installed or the
/// region is not what the CPU path builds, and the caller floods on the CPU.
pub(crate) fn flood(
    states: &[u16],
    present: &[bool],
    masks: &[u8],
    types: usize,
    h: usize,
    sky: &mut [u8],
    block: &mut [u8],
) -> bool {
    let Some(gpu) = GPU.get().and_then(Option::as_ref) else {
        return false;
    };
    let columns = W * W;
    let total = columns * h;
    if h == 0
        || types == 0
        || types > 4096
        || masks.len() < types * types
        || present.len() < columns
        || states.len() < total
        || sky.len() < total
        || block.len() < total
    {
        return false;
    }
    let params = [h as u32, types as u32, columns as u32, 0];
    let states_buf = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Light flood states"),
            contents: cast_slice(
                &states[..total]
                    .iter()
                    .map(|&s| u32::from(s))
                    .collect::<Vec<u32>>(),
            ),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let present_buf = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Light flood present"),
            contents: cast_slice(
                &present[..columns]
                    .iter()
                    .map(|&p| u32::from(p))
                    .collect::<Vec<u32>>(),
            ),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let masks_buf = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Light flood masks"),
            contents: cast_slice(
                &masks[..types * types]
                    .iter()
                    .map(|&m| u32::from(m))
                    .collect::<Vec<u32>>(),
            ),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let params_buf = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Light flood params"),
            contents: cast_slice(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    // Neither channel changes until both read back, so a run that fails part
    // way through leaves the CPU path's seeds untouched.
    let mut sky_out = vec![0; total];
    let mut block_out = vec![0; total];
    let both = run(gpu, &states_buf, &present_buf, &masks_buf, &params_buf, h, sky, &mut sky_out)
        && run(
            gpu,
            &states_buf,
            &present_buf,
            &masks_buf,
            &params_buf,
            h,
            block,
            &mut block_out,
        );
    if !both {
        return false;
    }
    sky[..total].copy_from_slice(&sky_out);
    block[..total].copy_from_slice(&block_out);
    true
}

/// The passes for one channel, from its seeds in `light` to the fixed point in
/// `out`. False when the readback never lands, which leaves the caller on the
/// CPU engine.
fn run(
    gpu: &Gpu,
    states: &wgpu::Buffer,
    present: &wgpu::Buffer,
    masks: &wgpu::Buffer,
    params: &wgpu::Buffer,
    h: usize,
    light: &[u8],
    out: &mut [u8],
) -> bool {
    let total = W * W * h;
    let bytes = (total * 4) as u64;
    let seeds: Vec<u32> = light[..total].iter().map(|&v| u32::from(v)).collect();
    let a = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Light flood A"),
            contents: cast_slice(&seeds),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
    let b = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Light flood B"),
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let layout = gpu.pipeline.get_bind_group_layout(0);
    let bind = |input: &wgpu::Buffer, output: &wgpu::Buffer| {
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: states.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: present.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: masks.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: output.as_entire_binding(),
                },
            ],
        })
    };
    let ab = bind(&a, &b);
    let ba = bind(&b, &a);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    // One pass per relaxation, so the pass boundary orders each one after the
    // buffer the one before wrote.
    for i in 0..PASSES {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&gpu.pipeline);
        pass.set_bind_group(0, if i % 2 == 0 { &ab } else { &ba }, &[]);
        pass.dispatch_workgroups(W as u32 / 8, W as u32 / 8, (h as u32).div_ceil(2));
    }
    // Pass 0 reads A, so an odd number of passes ends in B.
    let last = if PASSES % 2 == 1 { &b } else { &a };
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Light flood readback"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_buffer_to_buffer(last, 0, &staging, 0, bytes);
    gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    staging.map_async(wgpu::MapMode::Read, .., move |r| {
        let _ = tx.send(r);
    });
    if gpu.device.poll(wgpu::PollType::wait_indefinitely()).is_err() {
        return false;
    }
    let Ok(Ok(())) = rx.recv() else {
        return false;
    };
    let mapped = staging.get_mapped_range(..).unwrap();
    for (out, &v) in out.iter_mut().zip(cast_slice::<u8, u32>(&mapped)) {
        *out = v.min(15) as u8;
    }
    true
}
