//! HELIO PATCH: compute passes recorded into the command buffer that is open
//! already, without one of their own.

use wgpu_test::{
    apply, gpu_test, GpuTestConfiguration, GpuTestInitializer, TestParameters, TestingContext,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.extend([
        COMPUTE_PASSES_SEE_EARLIER_WRITES,
        COMPUTE_PASS_READS_DISCARDED_AS_ZERO,
    ]);
}

const TEXELS: u32 = 4;
const OUT_SIZE: u64 = (TEXELS * 4) as u64;
/// 1.0 in `Rgba8Unorm`, as the texture is written and as it is read.
const FULL: u32 = 255;

const SHADER: &str = "
    @group(0) @binding(0) var image: texture_2d<f32>;
    @group(0) @binding(1) var<storage, read_write> out: array<u32, 4>;

    @compute @workgroup_size(4)
    fn add_image(@builtin(global_invocation_id) id: vec3u) {
        out[id.x] += u32(round(textureLoad(image, vec2u(id.x, 0), 0).x * 255.0));
    }

    @group(1) @binding(0) var<storage, read_write> values: array<u32, 4>;

    @compute @workgroup_size(4)
    fn double(@builtin(global_invocation_id) id: vec3u) {
        values[id.x] = values[id.x] * 2;
    }
";

fn parameters() -> TestParameters {
    TestParameters::default()
        .downlevel_flags(wgpu::DownlevelFlags::COMPUTE_SHADERS)
        .limits(wgpu::Limits::downlevel_defaults())
}

struct Resources {
    image: wgpu::TextureView,
    out: wgpu::Buffer,
    readback: wgpu::Buffer,
    add_image: wgpu::ComputePipeline,
    double: wgpu::ComputePipeline,
    add_group: wgpu::BindGroup,
    double_group: wgpu::BindGroup,
}

impl Resources {
    fn new(ctx: &TestingContext) -> Self {
        let device = &ctx.device;
        let image = device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: TEXELS,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default());
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: OUT_SIZE,
                usage,
                mapped_at_creation: false,
            })
        };
        let out = buffer(
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        );
        let readback = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = |entry_point| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let add_image = pipeline("add_image");
        let double = pipeline("double");
        let add_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &add_image.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&image),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out.as_entire_binding(),
                },
            ],
        });
        let double_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &double.get_bind_group_layout(1),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: out.as_entire_binding(),
            }],
        });
        Self {
            image,
            out,
            readback,
            add_image,
            double,
            add_group,
            double_group,
        }
    }

    fn fill_image(&self, encoder: &mut wgpu::CommandEncoder, store: wgpu::StoreOp) {
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.image,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                    store,
                },
            })],
            ..Default::default()
        });
    }

    fn add_image(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.add_image);
        pass.set_bind_group(0, &self.add_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    fn double(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.double);
        pass.set_bind_group(1, &self.double_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    async fn submit_and_read(
        &self,
        ctx: &TestingContext,
        mut encoder: wgpu::CommandEncoder,
    ) -> Vec<u32> {
        encoder.copy_buffer_to_buffer(&self.out, 0, &self.readback, 0, OUT_SIZE);
        ctx.queue.submit(Some(encoder.finish()));
        self.readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |_| {});
        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();
        let view = self.readback.slice(..).get_mapped_range().unwrap();
        bytemuck::cast_slice(&view).to_vec()
    }
}

/// Compute passes one after another, and between render passes and copies, each
/// read what the commands before them wrote.
#[apply(gpu_test!)]
static COMPUTE_PASSES_SEE_EARLIER_WRITES: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(parameters())
    .run_async(|ctx| async move {
        let resources = Resources::new(&ctx);
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&resources.out, 0, None);
        resources.fill_image(&mut encoder, wgpu::StoreOp::Store);
        resources.add_image(&mut encoder);
        resources.double(&mut encoder);
        resources.double(&mut encoder);
        resources.fill_image(&mut encoder, wgpu::StoreOp::Store);
        resources.add_image(&mut encoder);
        let out = resources.submit_and_read(&ctx, encoder).await;
        assert_eq!(out, [FULL * 5; TEXELS as usize]);
    });

/// A texture that a render pass discarded reads as zero in a compute pass of the
/// same encoder, and the passes around it keep their order.
#[apply(gpu_test!)]
static COMPUTE_PASS_READS_DISCARDED_AS_ZERO: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(parameters())
    .run_async(|ctx| async move {
        let resources = Resources::new(&ctx);
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        resources.fill_image(&mut encoder, wgpu::StoreOp::Store);
        resources.add_image(&mut encoder);
        resources.fill_image(&mut encoder, wgpu::StoreOp::Discard);
        resources.double(&mut encoder);
        resources.add_image(&mut encoder);
        resources.double(&mut encoder);
        let out = resources.submit_and_read(&ctx, encoder).await;
        assert_eq!(out, [FULL * 4; TEXELS as usize]);
    });
