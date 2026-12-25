//! Compiled shaders, kept by what they were compiled from.

use alloc::{sync::Arc, vec::Vec};
use core::mem::size_of;

use hashbrown::HashMap;
use windows::Win32::{Graphics::Direct3D12, Security::Cryptography};

use crate::auxil::dxgi::result::HResult as _;

/// The most bytecode one [`ShaderCache`] holds. The least recently used shaders go first.
const MAX_BYTES: usize = 256 << 20;

/// Owned bytecode, never the compiler's blob: the shader cache shares it across threads, and the
/// reference count of FXC's `ID3DBlob` is not thread-safe.
#[derive(Clone, Debug)]
pub(super) struct CompiledShader(Arc<[u8]>);

impl From<&[u8]> for CompiledShader {
    fn from(bytecode: &[u8]) -> Self {
        Self(Arc::from(bytecode))
    }
}

impl CompiledShader {
    pub(super) fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    pub(super) fn create_native_shader(&self) -> Direct3D12::D3D12_SHADER_BYTECODE {
        Direct3D12::D3D12_SHADER_BYTECODE {
            pShaderBytecode: self.0.as_ptr().cast(),
            BytecodeLength: self.0.len(),
        }
    }
}

/// SHA-256 of everything that decides the bytecode, except the compiler itself (see
/// `CompilerContainer::pipeline_cache_validation_key`).
///
/// A cryptographic hash, because a shader that collided with another would run in its place.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct ShaderCacheKey([u8; Self::LEN]);

impl ShaderCacheKey {
    const LEN: usize = 32;

    /// `parts` are length-prefixed, so no two lists of parts hash the same bytes.
    pub(super) fn new(parts: &[&[u8]]) -> Result<Self, crate::DeviceError> {
        let mut input =
            Vec::with_capacity(parts.iter().map(|part| size_of::<u64>() + part.len()).sum());
        for part in parts {
            input.extend_from_slice(&(part.len() as u64).to_le_bytes());
            input.extend_from_slice(part);
        }
        let mut key = [0; Self::LEN];
        unsafe {
            Cryptography::BCryptHash(
                Cryptography::BCRYPT_SHA256_ALG_HANDLE,
                None,
                &input,
                &mut key,
            )
        }
        .ok()
        .into_device_result("BCryptHash")?;
        Ok(Self(key))
    }

    pub(super) fn truncated(self) -> [u8; 16] {
        core::array::from_fn(|i| self.0[i])
    }
}

#[derive(Debug)]
struct Entry {
    shader: CompiledShader,
    /// [`ShaderCache::uses`] when the shader was last used.
    last_used: u64,
}

#[derive(Debug)]
pub(super) struct ShaderCache {
    entries: HashMap<ShaderCacheKey, Entry>,
    bytes: usize,
    max_bytes: usize,
    uses: u64,
}

impl Default for ShaderCache {
    fn default() -> Self {
        Self::with_max_bytes(MAX_BYTES)
    }
}

impl ShaderCache {
    fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            entries: HashMap::default(),
            bytes: 0,
            max_bytes,
            uses: 0,
        }
    }

    pub(super) fn get(&mut self, key: &ShaderCacheKey) -> Option<CompiledShader> {
        let entry = self.entries.get_mut(key)?;
        self.uses += 1;
        entry.last_used = self.uses;
        Some(entry.shader.clone())
    }

    pub(super) fn insert(&mut self, key: ShaderCacheKey, shader: CompiledShader) {
        self.uses += 1;
        self.bytes += shader.0.len();
        let entry = Entry {
            shader,
            last_used: self.uses,
        };
        if let Some(replaced) = self.entries.insert(key, entry) {
            self.bytes -= replaced.shader.0.len();
        }
        while self.bytes > self.max_bytes {
            let oldest = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(&key, _)| key);
            let Some(removed) = oldest.and_then(|key| self.entries.remove(&key)) else {
                break;
            };
            self.bytes -= removed.shader.0.len();
        }
    }

    /// The shaders, least recently used first: for each its key, its length and its bytecode.
    pub(super) fn to_bytes(&self) -> Vec<u8> {
        let mut entries: Vec<_> = self.entries.iter().collect();
        entries.sort_unstable_by_key(|(_, entry)| entry.last_used);

        let overhead = entries.len() * (ShaderCacheKey::LEN + size_of::<u64>());
        let mut data = Vec::with_capacity(overhead + self.bytes);
        for (key, Entry { shader, .. }) in entries {
            data.extend_from_slice(&key.0);
            data.extend_from_slice(&(shader.0.len() as u64).to_le_bytes());
            data.extend_from_slice(&shader.0);
        }
        data
    }

    /// Reads what [`Self::to_bytes`] wrote, up to the first shader that is not whole.
    pub(super) fn from_bytes(data: &[u8]) -> Self {
        let mut cache = Self::default();
        cache.read(data);
        cache
    }

    fn read(&mut self, mut data: &[u8]) {
        while let Some((&key, rest)) = data.split_first_chunk() {
            let Some((&len, rest)) = rest.split_first_chunk() else {
                break;
            };
            let Some((shader, rest)) = usize::try_from(u64::from_le_bytes(len))
                .ok()
                .and_then(|len| rest.split_at_checked(len))
            else {
                break;
            };
            self.insert(ShaderCacheKey(key), shader.into());
            data = rest;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(name: &str) -> ShaderCacheKey {
        ShaderCacheKey::new(&[name.as_bytes()]).unwrap()
    }

    fn shader(byte: u8, len: usize) -> CompiledShader {
        alloc::vec![byte; len].as_slice().into()
    }

    fn holds(cache: &ShaderCache, name: &str) -> bool {
        cache.entries.contains_key(&key(name))
    }

    #[test]
    fn a_key_tells_its_parts_apart() {
        let key = |parts: &[&[u8]]| ShaderCacheKey::new(parts).unwrap();
        assert_eq!(key(&[b"ab", b"c"]), key(&[b"ab", b"c"]));
        assert_ne!(key(&[b"ab", b"c"]), key(&[b"a", b"bc"]));
        assert_ne!(key(&[b"ab"]), key(&[b"ab", b""]));
    }

    #[test]
    fn many_small_shaders_all_stay() {
        let mut cache = ShaderCache::with_max_bytes(1000);
        for i in 0..1000 {
            cache.insert(key(&alloc::format!("{i}")), shader(0, 1));
        }
        assert_eq!(cache.entries.len(), 1000);
    }

    #[test]
    fn the_least_recently_used_goes_first() {
        let mut cache = ShaderCache::with_max_bytes(30);
        cache.insert(key("a"), shader(1, 10));
        cache.insert(key("b"), shader(2, 10));
        cache.insert(key("c"), shader(3, 10));
        assert!(cache.get(&key("a")).is_some());
        cache.insert(key("d"), shader(4, 10));
        assert!(holds(&cache, "a") && !holds(&cache, "b"));
        assert!(holds(&cache, "c") && holds(&cache, "d"));
        assert_eq!(cache.bytes, 30);
    }

    #[test]
    fn replacing_a_shader_counts_it_once() {
        let mut cache = ShaderCache::with_max_bytes(30);
        cache.insert(key("a"), shader(1, 20));
        cache.insert(key("a"), shader(2, 10));
        assert_eq!((cache.entries.len(), cache.bytes), (1, 10));
    }

    #[test]
    fn a_shader_over_the_limit_is_not_kept() {
        let mut cache = ShaderCache::with_max_bytes(30);
        cache.insert(key("a"), shader(1, 31));
        assert_eq!((cache.entries.len(), cache.bytes), (0, 0));
    }

    #[test]
    fn saved_shaders_come_back_with_their_order_of_use() {
        let mut cache = ShaderCache::default();
        cache.insert(key("a"), shader(1, 10));
        cache.insert(key("empty"), shader(0, 0));
        cache.insert(key("b"), shader(2, 20));
        cache.get(&key("a")).unwrap();

        let data = cache.to_bytes();
        let mut loaded = ShaderCache::from_bytes(&data);
        assert_eq!(loaded.to_bytes(), data);
        assert_eq!(&*loaded.get(&key("b")).unwrap().0, &[2; 20]);

        let mut small = ShaderCache::with_max_bytes(10);
        small.read(&data);
        assert!(holds(&small, "a") && !holds(&small, "b"));
    }

    #[test]
    fn cut_data_gives_the_whole_shaders_before_the_cut() {
        let mut cache = ShaderCache::default();
        cache.insert(key("a"), shader(1, 10));
        let first = cache.to_bytes().len();
        cache.insert(key("b"), shader(2, 20));
        let data = cache.to_bytes();
        for cut in 0..data.len() {
            let loaded = ShaderCache::from_bytes(&data[..cut]);
            assert_eq!(loaded.entries.len(), usize::from(cut >= first));
        }
    }

    #[test]
    fn a_length_past_the_end_is_ignored() {
        let mut data = key("a").0.to_vec();
        data.extend_from_slice(&u64::MAX.to_le_bytes());
        data.extend_from_slice(&[0; 8]);
        assert!(ShaderCache::from_bytes(&data).entries.is_empty());
    }
}
