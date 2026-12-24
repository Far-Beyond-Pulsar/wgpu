use alloc::vec::Vec;

#[cfg(any(feature = "serde", test))]
use serde::{Deserialize, Serialize};

#[cfg(doc)]
use crate::{Features, VertexFormat};

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
/// Descriptor for all size defining attributes of a single triangle geometry inside a bottom level acceleration structure.
pub struct BlasTriangleGeometrySizeDescriptor {
    /// Format of a vertex position, must be [`VertexFormat::Float32x3`]
    /// with just [`Features::EXPERIMENTAL_RAY_QUERY`]
    /// but [`Features::EXTENDED_ACCELERATION_STRUCTURE_VERTEX_FORMATS`] adds more.
    pub vertex_format: crate::VertexFormat,
    /// Number of vertices.
    pub vertex_count: u32,
    /// Format of an index. Only needed if an index buffer is used.
    /// If `index_format` is provided `index_count` is required.
    pub index_format: Option<crate::IndexFormat>,
    /// Number of indices. Only needed if an index buffer is used.
    /// If `index_count` is provided `index_format` is required.
    pub index_count: Option<u32>,
    /// Flags for the geometry.
    pub flags: AccelerationStructureGeometryFlags,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
/// Descriptor for size-defining attributes of one AABB geometry group in a bottom level acceleration structure.
///
/// Each primitive is one axis-aligned bounding box, typically stored as two `vec3<f32>` min/max corners.
pub struct BlasAABBGeometrySizeDescriptor {
    /// Number of AABB primitives in this geometry.
    pub primitive_count: u32,
    /// Flags for the geometry.
    pub flags: AccelerationStructureGeometryFlags,
}

/// Minimum stride for AABB geometry (24 bytes: two `vec3<f32>`).
pub const AABB_GEOMETRY_MIN_STRIDE: crate::BufferAddress = 24;

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
/// Descriptor for all size defining attributes of all geometries inside a bottom level acceleration structure.
pub enum BlasGeometrySizeDescriptors {
    /// Triangle geometry version.
    Triangles {
        /// Descriptor for each triangle geometry.
        descriptors: Vec<BlasTriangleGeometrySizeDescriptor>,
    },
    /// AABB geometry version.
    AABBs {
        /// Descriptor for each AABB geometry.
        descriptors: Vec<BlasAABBGeometrySizeDescriptor>,
    },
}

/// The highest [`OpacityMicromapTriangle::subdivision_level`].
pub const MAX_OPACITY_MICROMAP_SUBDIVISION_LEVEL: u16 = 12;

/// How the micro-triangles of an opacity micromap are stored.
#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, bytemuck::NoUninit)]
pub enum OpacityMicromapFormat {
    /// One bit for each micro-triangle: 0 is transparent, 1 is opaque.
    TwoState = 1,
    /// Two bits for each micro-triangle: 0 is transparent, 1 is opaque, 2 is unknown
    /// (transparent if a trace forces two states), 3 is unknown (opaque if a trace forces two
    /// states). An unknown micro-triangle returns a candidate to the shader, as geometry with
    /// no micromap does.
    FourState = 2,
}

impl OpacityMicromapFormat {
    /// The bytes one triangle with `subdivision_level` takes in [`BlasTriangleOpacity::data`].
    #[must_use]
    pub const fn triangle_size(self, subdivision_level: u16) -> u32 {
        let bits: u32 = match self {
            Self::TwoState => 1,
            Self::FourState => 2,
        };
        (bits << (2 * subdivision_level as u32)).div_ceil(8)
    }
}

/// One entry of an opacity micromap: the states of the `4^subdivision_level` micro-triangles
/// of a triangle. Several triangles can use the same entry.
///
/// The micro-triangles are stored from the lowest bit up, in the order [`Self::split`] gives.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, bytemuck::NoUninit)]
pub struct OpacityMicromapTriangle {
    /// Where the states start, in bytes from the start of [`BlasTriangleOpacity::data`].
    pub data_offset: u32,
    /// How many times the triangle is split in four, at most
    /// [`MAX_OPACITY_MICROMAP_SUBDIVISION_LEVEL`].
    pub subdivision_level: u16,
    /// How the states are stored.
    pub format: OpacityMicromapFormat,
}

impl OpacityMicromapTriangle {
    /// Splits a triangle in four, in the order the micro-triangles are stored: all states inside
    /// the first part come before those inside the second, and so on. Splitting the parts again,
    /// `subdivision_level` times in all, gives the micro-triangles.
    ///
    /// `corners` are the three vertices in order, in any space (positions, texture coordinates).
    #[must_use]
    pub fn split<const N: usize>(corners: [[f32; N]; 3]) -> [[[f32; N]; 3]; 4] {
        let middle =
            |p: [f32; N], q: [f32; N]| core::array::from_fn(|axis| (p[axis] + q[axis]) * 0.5);
        let [a, b, c] = corners;
        let (ab, bc, ca) = (middle(a, b), middle(b, c), middle(c, a));
        [[a, ab, ca], [ca, bc, ab], [ab, b, bc], [bc, ca, c]]
    }
}

/// The opacity micromap of one triangle geometry in a bottom level acceleration structure.
///
/// Where the micromap is opaque or transparent, a ray query commits the hit or skips it without
/// returning a candidate. This applies to geometry without
/// [`AccelerationStructureGeometryFlags::OPAQUE`].
#[derive(Copy, Clone, Debug)]
pub struct BlasTriangleOpacity<'a> {
    /// The entries that `indices` refers to.
    pub micromaps: &'a [OpacityMicromapTriangle],
    /// The states of all entries.
    pub data: &'a [u8],
    /// For each triangle of the geometry, its entry in `micromaps`, or one of the `ALL_*` values
    /// for a triangle that has one state everywhere.
    pub indices: &'a [i32],
}

impl BlasTriangleOpacity<'_> {
    /// The index of a triangle that is transparent everywhere.
    pub const ALL_TRANSPARENT: i32 = -1;
    /// The index of a triangle that is opaque everywhere.
    pub const ALL_OPAQUE: i32 = -2;
    /// The index of a triangle that is unknown everywhere (transparent if a trace forces two
    /// states).
    pub const ALL_UNKNOWN_TRANSPARENT: i32 = -3;
    /// The index of a triangle that is unknown everywhere (opaque if a trace forces two states).
    pub const ALL_UNKNOWN_OPAQUE: i32 = -4;
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
/// Update mode for acceleration structure builds.
pub enum AccelerationStructureUpdateMode {
    /// Always perform a full build.
    Build,
    /// Update (refit) the structure in place when a build allows it, else perform a full build.
    ///
    /// An update keeps the tree of the last full build and only moves it to the new input
    /// data. It is much cheaper than a build, but trace performance drops as the inputs drift
    /// from those of the last full build, so it suits deforming geometry (skinning, cloth) and
    /// moving instances, with a full build every few frames (`Blas::request_rebuild`,
    /// `Tlas::request_rebuild` in `wgpu`).
    ///
    /// Requires [`AccelerationStructureFlags::ALLOW_UPDATE`].
    ///
    /// A build is an update when the structure was last built by `wgpu` (not by `as_hal` code
    /// marked with `mark_acceleration_structures_built`), no rebuild was requested, and:
    /// - for a BLAS, the build keeps, per geometry, the size descriptor (vertex format and
    ///   count, index format and count, AABB count, flags), the index buffer and first index,
    ///   and whether a transform buffer is used, as well as the number and kind of geometries.
    ///   Vertex data (buffer, first vertex, stride, positions), transform contents and AABB data
    ///   may change.
    /// - for a TLAS, the build keeps the number of instances. Transforms, masks, custom data and
    ///   the BLAS each instance refers to may change.
    ///
    /// The caller must also keep the index values of an indexed BLAS, which `wgpu` cannot check,
    /// and must not make a triangle active or inactive (a vertex with a NaN position makes it
    /// inactive). Request a rebuild when either changes.
    PreferUpdate,
}

/// The device memory an acceleration structure takes, as the backend sized it.
///
/// Returned by `Blas::sizes` and `Tlas::sizes` in `wgpu`, for memory accounting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AccelerationStructureSizes {
    /// Bytes of the acceleration structure itself. For a compacted BLAS, its compacted size.
    /// Includes the opacity micromaps, which a BLAS shares with its compacted copy.
    pub structure: crate::BufferAddress,
    /// Scratch bytes a full build needs. Scratch memory is allocated for the builds that use it
    /// and freed once they are done.
    pub build_scratch: crate::BufferAddress,
    /// Scratch bytes an update (refit) needs.
    pub update_scratch: crate::BufferAddress,
    /// Bytes of the buffer a TLAS's instances are uploaded into; zero for a BLAS.
    pub instances: crate::BufferAddress,
}

#[repr(C)]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
/// Descriptor for creating a bottom level acceleration structure.
pub struct CreateBlasDescriptor<L> {
    /// Label for the bottom level acceleration structure.
    pub label: L,
    /// Flags for the bottom level acceleration structure.
    pub flags: AccelerationStructureFlags,
    /// Update mode for the bottom level acceleration structure.
    pub update_mode: AccelerationStructureUpdateMode,
}

impl<L> CreateBlasDescriptor<L> {
    /// Takes a closure and maps the label of the blas descriptor into another.
    pub fn map_label<'a, K>(&'a self, fun: impl FnOnce(&'a L) -> K) -> CreateBlasDescriptor<K> {
        CreateBlasDescriptor {
            label: fun(&self.label),
            flags: self.flags,
            update_mode: self.update_mode,
        }
    }
}

#[repr(C)]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
/// Descriptor for creating a top level acceleration structure.
pub struct CreateTlasDescriptor<L> {
    /// Label for the top level acceleration structure.
    pub label: L,
    /// Number of instances that can be stored in the acceleration structure.
    pub max_instances: u32,
    /// Flags for the bottom level acceleration structure.
    pub flags: AccelerationStructureFlags,
    /// Update mode for the bottom level acceleration structure.
    pub update_mode: AccelerationStructureUpdateMode,
}

impl<L> CreateTlasDescriptor<L> {
    /// Takes a closure and maps the label of the blas descriptor into another.
    pub fn map_label<'a, K>(&'a self, fun: impl FnOnce(&'a L) -> K) -> CreateTlasDescriptor<K> {
        CreateTlasDescriptor {
            label: fun(&self.label),
            flags: self.flags,
            update_mode: self.update_mode,
            max_instances: self.max_instances,
        }
    }
}

bitflags::bitflags!(
    /// Flags for acceleration structures
    #[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
    #[cfg_attr(feature = "serde", serde(transparent))]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct AccelerationStructureFlags: u8 {
        /// Allow the acceleration structure to be updated (refit) instead of rebuilt. Required
        /// by [`AccelerationStructureUpdateMode::PreferUpdate`]; it may make builds slower and
        /// the structure larger, so set it only on structures that are updated.
        const ALLOW_UPDATE = 1 << 0;
        /// Allow the acceleration structure to be compacted in a copy operation
        /// (`Blas::prepare_for_compaction`, `CommandEncoder::compact_blas`).
        ///
        /// Some backends allocate structures with this flag from memory meant for
        /// short-lived resources. Only set it on structures you compact soon after building.
        const ALLOW_COMPACTION = 1 << 1;
        /// Optimize for fast ray tracing performance, recommended if the geometry is unlikely
        /// to change (e.g. in a game: non-interactive scene geometry)
        const PREFER_FAST_TRACE = 1 << 2;
        /// Optimize for fast build time, recommended if geometry is likely to change frequently
        /// (e.g. in a game: player model).
        const PREFER_FAST_BUILD = 1 << 3;
        /// Optimize for low memory footprint (both while building and in the output BLAS).
        const LOW_MEMORY = 1 << 4;
        /// Use `BlasTriangleGeometry::transform_buffer` when building a BLAS (only allowed in
        /// BLAS creation)
        const USE_TRANSFORM = 1 << 5;
        /// Allow retrieval of the vertices of the triangle hit by a ray.
        const ALLOW_RAY_HIT_VERTEX_RETURN = 1 << 6;
    }
);

bitflags::bitflags!(
    /// Flags for acceleration structure geometries
    #[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
    #[cfg_attr(feature = "serde", serde(transparent))]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct AccelerationStructureGeometryFlags: u8 {
        /// Is OPAQUE (there is no alpha test). This disables any-hit shaders on a ray tracing pipeline
        /// and automatically commits triangle intersections when using ray queries, meaning it does not
        /// have to return to user code.
        const OPAQUE = 1 << 0;
        /// Without this flag, any primitive (triangle or AABB) may invoke multiple any-hit shaders
        /// (an implementation could, for example, split primitives if they got too large), if this
        /// flag in present only one hit on a primitive may invoke an any-hit shader. This is
        /// recommended if the any-hit shader is expensive, but you cannot use
        /// [`AccelerationStructureGeometryFlags::OPAQUE`]. With ray queries, this likewise limits
        /// each primitive to returning at most one candidate intersection.
        const NO_DUPLICATE_ANY_HIT_INVOCATION = 1 << 1;
    }
);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
/// What a copy between acceleration structures should do
pub enum AccelerationStructureCopy {
    /// Directly duplicate an acceleration structure to another
    Clone,
    /// Duplicate and compact an acceleration structure
    Compact,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
/// What type the data of an acceleration structure is
pub enum AccelerationStructureType {
    /// The types of the acceleration structure are triangles
    Triangles,
    /// The types of the acceleration structure are axis aligned bounding boxes
    AABBs,
    /// The types of the acceleration structure are instances
    Instances,
}

/// Alignment requirement for transform buffers used in acceleration structure builds
pub const TRANSFORM_BUFFER_ALIGNMENT: crate::BufferAddress = 16;

/// Alignment requirement for instance buffers used in acceleration structure builds (`build_acceleration_structures_unsafe_tlas`)
pub const INSTANCE_BUFFER_ALIGNMENT: crate::BufferAddress = 16;

bitflags::bitflags! {
    /// Flags for the instances in top level acceleration structures
    #[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
    #[cfg_attr(feature = "serde", serde(transparent))]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct AccelerationStructureInstanceFlags: u8 {
        /// Changes the front face from the default of clockwise
        /// to counterclockwise.
        const FRONT_FACE_CCW = 1 << 0;
        /// Forces the instance to be treated as if it was opaque. This overrides
        /// [AccelerationStructureGeometryFlags] and is in turn overridden by the ray flags in
        /// the shader.
        const FORCE_OPAQUE = 1 << 1;
        /// Forces the instance to be treated as if it was not opaque. This overrides
        /// [AccelerationStructureGeometryFlags] and is in turn overridden by the ray flags in
        /// the shader.
        const FORCE_NO_OPAQUE = 1 << 2;
    }
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;

    /// `BarycentricsToSpaceFillingCurveIndex` from the specification of
    /// `VK_EXT_opacity_micromap`.
    fn index_of(u: f32, v: f32, level: u32) -> u32 {
        let side = 1u32 << level;
        let (fu, fv) = (u * side as f32, v * side as f32);
        let (mut iu, mut iv) = (fu as u32, fv as u32);
        let (uf, vf) = (fu - iu as f32, fv - iv as f32);
        iu = iu.min(side - 1);
        iv = iv.min(side - 1);
        let iuv = iu + iv;
        if iuv >= side {
            iu -= iuv - side + 1;
        }
        let mut iw = !(iu + iv);
        if uf + vf >= 1.0 && iuv < side - 1 {
            iw = iw.wrapping_sub(1);
        }
        let b0 = !(iu ^ iw) & (side - 1);
        let t = (iu ^ iv) & b0;
        let f = [1, 2, 4, 8].iter().fold(t, |f, shift| f ^ (f >> shift));
        let b1 = ((f ^ iu) & !b0) | t;
        (0..level).fold(0, |index, bit| {
            index | ((b0 >> bit) & 1) << (2 * bit) | ((b1 >> bit) & 1) << (2 * bit + 1)
        })
    }

    #[test]
    fn splitting_a_triangle_gives_the_storage_order() {
        for level in 0..=6 {
            let mut parts = vec![[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]];
            for _ in 0..level {
                parts = parts
                    .into_iter()
                    .flat_map(OpacityMicromapTriangle::split)
                    .collect::<Vec<_>>();
            }
            for (index, [a, b, c]) in parts.iter().enumerate() {
                let [u, v]: [f32; 2] = core::array::from_fn(|i| (a[i] + b[i] + c[i]) / 3.0);
                assert_eq!(index_of(u, v, level), index as u32, "level {level}");
            }
        }
    }

    #[test]
    fn opacity_triangle_sizes_are_whole_bytes() {
        let sizes =
            |format: OpacityMicromapFormat| [0, 1, 2, 3, 12].map(|l| format.triangle_size(l));
        assert_eq!(
            sizes(OpacityMicromapFormat::TwoState),
            [1, 1, 2, 8, 1 << 21]
        );
        assert_eq!(
            sizes(OpacityMicromapFormat::FourState),
            [1, 1, 4, 16, 1 << 22]
        );
    }
}
