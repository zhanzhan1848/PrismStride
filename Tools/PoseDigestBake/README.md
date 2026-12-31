# PoseDigestBake

Bake the optional vertex digest cache from cooked character assets. Build the tool with the same target architecture and engine configuration as the player. The mesh must have one submesh at LOD 0 and a skeleton with matching skin weights. Lower LODs may be present. Set BUILD_DIR, PROJECT_DIR and BIN_DIR to absolute paths for your CMake build, project and executable directory.

```sh
cmake --build "$BUILD_DIR" --config Release --target PoseDigestBake
cd "$PROJECT_DIR/Content/DefaultPlay"
"$BIN_DIR/PoseDigestBake" robot_v1_play.mesh robot_v1_play.skel robot_v1_play.anims
```

Ship the resulting `robot_v1_play.skel.poses` beside `robot_v1_play.skel`. Rebuild it when the mesh, skeleton, weights, animation set or engine skinning implementation changes. Missing cache entries use the normal runtime calculation.

The tool exits with 0 after publishing the complete file by rename, 2 for wrong arguments and 1 on input, bake or output failure. A failed bake leaves the previous cache in place. If a killed process left a `.poses.tmp` file, check that no bake is running before moving it aside.
