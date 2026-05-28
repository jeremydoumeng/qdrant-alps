# Qdrant server build on Alps GH200

Prebuilt aarch64 Qdrant binaries bundle jemalloc compiled for 4K pages
and crash on Alps GH200 (64K pages) with
`<jemalloc>: Unsupported system page size`. The build script rebuilds
Qdrant from source with `JEMALLOC_SYS_WITH_LG_PAGE=16` so jemalloc
matches the system.

## Usage

```bash
./scripts/build_qdrant_alps.sh              # default: v1.17.1
./scripts/build_qdrant_alps.sh v1.18.0      # pin a different release
```

Output binary: `qdrant-src/target/release/qdrant`
