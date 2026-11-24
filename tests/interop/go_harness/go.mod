// The interoperability harness uses the third-party IEC 60870-5-104
// implementation github.com/otfabric/go-iec104 (MIT licence).
//
// The dependency is pinned to the upstream published release v0.1.1
// (2026-10-31) so the verification is traceable to a specific, immutable
// upstream artifact rather than to a mutable local checkout.
//
// The module is resolved from the local Go module cache, so the build works
// without network access. The cache is populated with:
//
//	go mod download github.com/otfabric/go-iec104@v0.1.1
//
// If the cache is unavailable, a local checkout can be used instead by
// pointing GO_IEC104_SRC at it and re-adding the `replace` directive below.
module trafficllm/iec104interop

go 1.23

require github.com/otfabric/go-iec104 v0.1.1
