const { getDefaultConfig } = require('expo/metro-config');

const config = getDefaultConfig(__dirname);

// Enable bundling 3D glTF/GLB meshes for M4a/M4b (expo-gl / react-three-fiber)
config.resolver.assetExts = [...new Set([...config.resolver.assetExts, 'glb', 'gltf'])];

module.exports = config;
