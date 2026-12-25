//! The opacity micromaps of a [`Blas`](crate::resource::Blas).

use alloc::{boxed::Box, sync::Arc, vec::Vec};
use core::mem::ManuallyDrop;

use thiserror::Error;
use wgt::{
    error::{ErrorType, WebGpuError},
    BlasTriangleOpacity,
};

use crate::{
    device::{Device, DeviceError, MissingFeatures},
    hal_label,
};

#[derive(Clone, Debug, Error)]
pub enum CreateBlasOpacityError {
    #[error(transparent)]
    Device(#[from] DeviceError),
    #[error(transparent)]
    MissingFeatures(#[from] MissingFeatures),
    #[error("The BLAS has {0} triangle geometries, but opacity was given for {1}")]
    GeometryCount(usize, usize),
    #[error("Opacity is not allowed with the flag `AccelerationStructureFlags::ALLOW_UPDATE`")]
    AllowUpdate,
    #[error(
        "Geometry {geometry} has {triangles} triangles, but its opacity has {indices} indices"
    )]
    IndexCount {
        geometry: usize,
        triangles: u32,
        indices: usize,
    },
    #[error("The opacity index {index} of geometry {geometry} is not one of its {micromaps} micromaps or an `ALL_*` value")]
    InvalidIndex {
        geometry: usize,
        index: i32,
        micromaps: usize,
    },
    #[error("Micromap {micromap} of geometry {geometry} has subdivision level {level}, but the maximum is {max}", max = wgt::MAX_OPACITY_MICROMAP_SUBDIVISION_LEVEL)]
    SubdivisionLevel {
        geometry: usize,
        micromap: usize,
        level: u16,
    },
    #[error("Micromap {micromap} of geometry {geometry} takes {size} B from offset {offset}, but the opacity has {available} B of data")]
    DataRange {
        geometry: usize,
        micromap: usize,
        offset: u32,
        size: u32,
        available: usize,
    },
}

impl WebGpuError for CreateBlasOpacityError {
    fn webgpu_error_type(&self) -> ErrorType {
        match self {
            Self::Device(e) => e.webgpu_error_type(),
            Self::MissingFeatures(e) => e.webgpu_error_type(),
            Self::GeometryCount(..)
            | Self::AllowUpdate
            | Self::IndexCount { .. }
            | Self::InvalidIndex { .. }
            | Self::SubdivisionLevel { .. }
            | Self::DataRange { .. } => ErrorType::Validation,
        }
    }
}

/// The micromap itself, which a BLAS shares with its compacted copy.
#[derive(Debug)]
pub(crate) struct OpacityMicromap {
    raw: ManuallyDrop<Box<dyn hal::DynOpacityMicromap>>,
    device: Arc<Device>,
    size: wgt::BufferAddress,
}

impl OpacityMicromap {
    pub(crate) fn size(&self) -> wgt::BufferAddress {
        self.size
    }
}

impl Drop for OpacityMicromap {
    fn drop(&mut self) {
        // SAFETY: We are in the Drop impl and don't use `self.raw` after this point.
        let raw = unsafe { ManuallyDrop::take(&mut self.raw) };
        unsafe { self.device.raw().destroy_opacity_micromap(raw) };
    }
}

/// What the builds of a BLAS need for its opacity.
#[derive(Debug)]
pub(crate) struct BlasOpacity {
    device: Arc<Device>,
    /// Holds the entries, the states and the indices of all geometries.
    input: ManuallyDrop<Box<dyn hal::DynBuffer>>,
    geometries: Vec<Option<GeometryOpacity>>,
}

#[derive(Debug)]
struct GeometryOpacity {
    triangle_count: u32,
    indices_offset: wgt::BufferAddress,
    /// Over the triangles that use an entry of the micromap.
    triangle_usage: Vec<hal::OpacityMicromapUsage>,
    /// `None` if no triangle uses an entry.
    micromap: Option<GeometryMicromap>,
}

#[derive(Debug)]
struct GeometryMicromap {
    shared: Arc<OpacityMicromap>,
    /// Over the entries.
    usage: Vec<hal::OpacityMicromapUsage>,
    triangles_offset: wgt::BufferAddress,
    data_offset: wgt::BufferAddress,
    scratch_size: wgt::BufferAddress,
}

impl Drop for BlasOpacity {
    fn drop(&mut self) {
        // SAFETY: We are in the Drop impl and don't use `self.input` after this point.
        let input = unsafe { ManuallyDrop::take(&mut self.input) };
        unsafe { self.device.raw().destroy_buffer(input) };
    }
}

impl BlasOpacity {
    /// Returns `None` if no geometry has opacity.
    pub(crate) fn new(
        device: &Arc<Device>,
        label: Option<&str>,
        flags: wgt::AccelerationStructureFlags,
        sizes: &wgt::BlasGeometrySizeDescriptors,
        opacity: &[Option<BlasTriangleOpacity<'_>>],
    ) -> Result<Option<Self>, CreateBlasOpacityError> {
        if opacity.iter().all(Option::is_none) {
            return Ok(None);
        }
        device.require_features(wgt::Features::EXPERIMENTAL_OPACITY_MICROMAP)?;
        if flags.contains(wgt::AccelerationStructureFlags::ALLOW_UPDATE) {
            return Err(CreateBlasOpacityError::AllowUpdate);
        }
        let sizes = match sizes {
            wgt::BlasGeometrySizeDescriptors::Triangles { descriptors } => descriptors.as_slice(),
            wgt::BlasGeometrySizeDescriptors::AABBs { .. } => &[],
        };
        if sizes.len() != opacity.len() {
            return Err(CreateBlasOpacityError::GeometryCount(
                sizes.len(),
                opacity.len(),
            ));
        }

        let mut input = Vec::new();
        let mut geometries = Vec::with_capacity(opacity.len());
        for (geometry, (size, opacity)) in sizes.iter().zip(opacity).enumerate() {
            let Some(opacity) = opacity else {
                geometries.push(None);
                continue;
            };
            let triangle_count = triangle_count(size);
            validate(geometry, triangle_count, opacity)?;

            let triangle_usage = usages(
                opacity
                    .indices
                    .iter()
                    .filter_map(|&index| opacity.micromaps.get(usize::try_from(index).ok()?)),
            );
            let micromap = if triangle_usage.is_empty() {
                None
            } else {
                let usage = usages(opacity.micromaps.iter());
                // SAFETY: The feature is enabled.
                let build = unsafe { device.raw().get_opacity_micromap_build_sizes(&usage) };
                let raw = unsafe {
                    device
                        .raw()
                        .create_opacity_micromap(&hal::OpacityMicromapDescriptor {
                            label: hal_label(label, device.instance_flags),
                            size: build.micromap_size,
                        })
                }
                .map_err(|e| device.handle_hal_error_with_nonfatal_oom(e))?;
                Some(GeometryMicromap {
                    shared: Arc::new(OpacityMicromap {
                        raw: ManuallyDrop::new(raw),
                        device: device.clone(),
                        size: build.micromap_size,
                    }),
                    usage,
                    triangles_offset: push(&mut input, bytemuck::cast_slice(opacity.micromaps)),
                    data_offset: push(&mut input, opacity.data),
                    scratch_size: build.build_scratch_size,
                })
            };
            geometries.push(Some(GeometryOpacity {
                triangle_count,
                indices_offset: push(&mut input, bytemuck::cast_slice(opacity.indices)),
                triangle_usage,
                micromap,
            }));
        }

        Ok(Some(Self {
            input: ManuallyDrop::new(create_input(device, &input)?),
            device: device.clone(),
            geometries,
        }))
    }

    /// The micromaps that must outlive the BLAS and its compacted copy.
    pub(crate) fn micromaps(&self) -> Vec<Arc<OpacityMicromap>> {
        self.geometries
            .iter()
            .flatten()
            .filter_map(|geometry| Some(geometry.micromap.as_ref()?.shared.clone()))
            .collect()
    }

    /// The number of triangles a build must have in a geometry, if the geometry has opacity.
    pub(crate) fn triangle_count(&self, geometry: usize) -> Option<u32> {
        Some(self.geometries.get(geometry)?.as_ref()?.triangle_count)
    }

    /// The opacity of each geometry, to size or build the BLAS with.
    pub(crate) fn to_hal(
        &self,
    ) -> Vec<
        Option<
            hal::AccelerationStructureOpacity<'_, dyn hal::DynBuffer, dyn hal::DynOpacityMicromap>,
        >,
    > {
        self.geometries
            .iter()
            .map(|geometry| {
                let geometry = geometry.as_ref()?;
                Some(hal::AccelerationStructureOpacity {
                    usage: &geometry.triangle_usage,
                    micromap: geometry.micromap.as_ref().map(|m| m.shared.raw.as_ref()),
                    indices: self.input.as_ref(),
                    indices_offset: geometry.indices_offset,
                })
            })
            .collect()
    }

    /// The micromap builds that must come before a build of the BLAS. `scratch_offset` returns
    /// where in `scratch_buffer` a build can use the number of bytes it is given.
    pub(crate) fn builds(
        &self,
        mut scratch_offset: impl FnMut(wgt::BufferAddress) -> wgt::BufferAddress,
    ) -> Vec<MicromapBuild<'_>> {
        self.geometries
            .iter()
            .flatten()
            .filter_map(|geometry| geometry.micromap.as_ref())
            .map(|micromap| MicromapBuild {
                micromap,
                input: self.input.as_ref(),
                scratch_buffer_offset: scratch_offset(micromap.scratch_size),
            })
            .collect()
    }
}

/// A micromap build that has its place in a scratch buffer that is yet to be created.
pub(crate) struct MicromapBuild<'a> {
    micromap: &'a GeometryMicromap,
    input: &'a dyn hal::DynBuffer,
    scratch_buffer_offset: wgt::BufferAddress,
}

impl<'a> MicromapBuild<'a> {
    pub(crate) fn to_hal(
        &self,
        scratch_buffer: &'a dyn hal::DynBuffer,
    ) -> hal::BuildOpacityMicromapDescriptor<'a, dyn hal::DynBuffer, dyn hal::DynOpacityMicromap>
    {
        hal::BuildOpacityMicromapDescriptor {
            usage: &self.micromap.usage,
            input: self.input,
            triangles_offset: self.micromap.triangles_offset,
            data_offset: self.micromap.data_offset,
            destination: self.micromap.shared.raw.as_ref(),
            scratch_buffer,
            scratch_buffer_offset: self.scratch_buffer_offset,
        }
    }
}

pub(crate) fn triangle_count(size: &wgt::BlasTriangleGeometrySizeDescriptor) -> u32 {
    size.index_count.unwrap_or(size.vertex_count) / 3
}

fn validate(
    geometry: usize,
    triangles: u32,
    opacity: &BlasTriangleOpacity<'_>,
) -> Result<(), CreateBlasOpacityError> {
    if opacity.indices.len() != triangles as usize {
        return Err(CreateBlasOpacityError::IndexCount {
            geometry,
            triangles,
            indices: opacity.indices.len(),
        });
    }
    let micromaps = opacity.micromaps.len();
    for &index in opacity.indices {
        let valid = match usize::try_from(index) {
            Ok(index) => index < micromaps,
            Err(_) => index >= BlasTriangleOpacity::ALL_UNKNOWN_OPAQUE,
        };
        if !valid {
            return Err(CreateBlasOpacityError::InvalidIndex {
                geometry,
                index,
                micromaps,
            });
        }
    }
    for (micromap, entry) in opacity.micromaps.iter().enumerate() {
        let level = entry.subdivision_level;
        if level > wgt::MAX_OPACITY_MICROMAP_SUBDIVISION_LEVEL {
            return Err(CreateBlasOpacityError::SubdivisionLevel {
                geometry,
                micromap,
                level,
            });
        }
        let size = entry.format.triangle_size(level);
        if u64::from(entry.data_offset) + u64::from(size) > opacity.data.len() as u64 {
            return Err(CreateBlasOpacityError::DataRange {
                geometry,
                micromap,
                offset: entry.data_offset,
                size,
                available: opacity.data.len(),
            });
        }
    }
    Ok(())
}

fn usages<'a>(
    entries: impl Iterator<Item = &'a wgt::OpacityMicromapTriangle>,
) -> Vec<hal::OpacityMicromapUsage> {
    let mut usages = Vec::<hal::OpacityMicromapUsage>::new();
    for entry in entries {
        match usages.iter_mut().find(|usage| {
            usage.subdivision_level == entry.subdivision_level && usage.format == entry.format
        }) {
            Some(usage) => usage.count += 1,
            None => usages.push(hal::OpacityMicromapUsage {
                count: 1,
                subdivision_level: entry.subdivision_level,
                format: entry.format,
            }),
        }
    }
    usages
}

/// Appends `bytes` and returns where they start.
fn push(input: &mut Vec<u8>, bytes: &[u8]) -> wgt::BufferAddress {
    let offset = input
        .len()
        .next_multiple_of(hal::OPACITY_MICROMAP_INPUT_ALIGNMENT as usize);
    input.resize(offset, 0);
    input.extend_from_slice(bytes);
    offset as wgt::BufferAddress
}

fn create_input(device: &Device, bytes: &[u8]) -> Result<Box<dyn hal::DynBuffer>, DeviceError> {
    let size = bytes.len().max(1) as wgt::BufferAddress;
    let (raw, _) = unsafe {
        device.raw().create_buffer(&hal::BufferDescriptor {
            label: hal_label(
                Some("(wgpu internal) opacity micromap input"),
                device.instance_flags,
            ),
            size,
            usage: wgt::BufferUses::MAP_WRITE
                | wgt::BufferUses::BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT,
            memory_flags: hal::MemoryFlags::PREFER_COHERENT,
        })
    }
    .map_err(|e| device.handle_hal_error_with_nonfatal_oom(e))?;
    let mapping = match unsafe { device.raw().map_buffer(raw.as_ref(), 0..size) } {
        Ok(mapping) => mapping,
        Err(error) => {
            unsafe { device.raw().destroy_buffer(raw) };
            return Err(device.handle_hal_error(error));
        }
    };
    // SAFETY: The buffer is at least as large as `bytes`.
    unsafe {
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), mapping.ptr.as_ptr(), bytes.len());
        if !mapping.is_coherent {
            #[allow(clippy::single_range_in_vec_init)]
            device.raw().flush_mapped_ranges(raw.as_ref(), &[0..size]);
        }
        device.raw().unmap_buffer(raw.as_ref());
    }
    Ok(raw)
}
