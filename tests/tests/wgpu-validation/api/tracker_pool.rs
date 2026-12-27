//! HELIO PATCH: a tracker in the device's pool must hold no resource. One that did would keep
//! the resource alive, and with it the device that owns the pool, so neither would ever be freed.

use std::sync::Arc;

const SHADER: &str = "
@group(0) @binding(0)
var<storage, read_write> value: u32;

@compute @workgroup_size(1) fn main() {
    value += 1u;
}
";

/// Records and submits a compute pass, a render pass with an occlusion query and a copy.
fn submit_work(device: &wgpu::Device, queue: &wgpu::Queue) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let copy_dst = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4,
        usage: wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    // Goes through the queue's own encoder, whose tracker is pooled too.
    queue.write_buffer(&buffer, 0, &[0; 4]);
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
        label: None,
        ty: wgpu::QueryType::Occlusion,
        count: 1,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        cpass.set_pipeline(&pipeline);
        cpass.set_bind_group(0, &bind_group, &[]);
        cpass.dispatch_workgroups(1, 1, 1);
    }
    {
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations::default(),
            })],
            occlusion_query_set: Some(&query_set),
            ..Default::default()
        });
        rpass.begin_occlusion_query(0);
        rpass.end_occlusion_query();
    }
    encoder.copy_buffer_to_buffer(&buffer, 0, &copy_dst, 0, 4);
    queue.submit([encoder.finish()]);
}

#[test]
fn pooled_trackers_do_not_keep_the_device_alive() {
    let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());

    // The device owns this callback, so it lives until the device is freed.
    let alive = Arc::new(());
    let held_by_device = Arc::clone(&alive);
    device.set_device_lost_callback(move |_, _| {
        let _ = &held_by_device;
    });

    for _ in 0..3 {
        submit_work(&device, &queue);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }

    drop(queue);
    drop(device);
    assert_eq!(Arc::strong_count(&alive), 1, "the device was not freed");
}
