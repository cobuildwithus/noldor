# syntax=docker/dockerfile:1
# Cloud-agnostic multi-stage Dockerfile for `noldor`
# Runs identically on bare-metal Linux, $5 VPS, Intel TDX, AMD SEV-SNP, or AWS Nitro Enclaves.
#
# Reproducible enclave measurements (Intel TDX MRTD / AMD SEV-SNP MEASUREMENT / AWS Nitro PCR0):
# Floating tags (`rust:1.97-bookworm`, `gcr.io/distroless/cc-debian12:nonroot`) are convenient for
# development but can drift upstream and alter image digests. For reproducible enclave
# measurements, pin both `FROM` images to immutable `@sha256:...` digests (e.g. via
# `docker buildx imagetools inspect <image>` -> `FROM <image>@sha256:<digest>`) and build with:
#   docker build --build-arg SOURCE_DATE_EPOCH=0 -t noldor:0.2.0 .

# Matches workspace toolchain rustc 1.97.0 (satisfying mpz-fields MSRV 1.95 and aes 0.9.4 MSRV
# 1.89) while keeping Debian Bookworm glibc 2.36 matching gcr.io/distroless/cc-debian12:nonroot.
FROM rust:1.97-bookworm AS builder

ARG SOURCE_DATE_EPOCH=0
ENV SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH}
ENV CARGO_TERM_COLOR=never
# RUSTFLAGS overrides Cargo's target flags. The pinned ARM detectors expect
# AES/PMULL and SHA3/SHA512 in pairs. Use --build-arg ARM_CRYPTO_FLAGS=
# for portable images where only one member of a pair may be available.
ARG ARM_CRYPTO_FLAGS="--cfg aes_armv8 --cfg polyval_armv8 --cfg noldor_arm_hashes"
ENV RUSTFLAGS="${ARM_CRYPTO_FLAGS} --remap-path-prefix=/build=/src --remap-path-prefix=/usr/local/cargo=/cargo"

WORKDIR /build

# Copy manifests and source for locked reproducible build.
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY src ./src
COPY scripts/review_math.py ./scripts/review_math.py

# Cargo compares source mtimes with cached outputs. COPY can restore older
# mtimes when switching branches, so invalidate the local crates on a layer
# miss and smoke-test the stripped verifier before copying it to the image.
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/cargo/git \
    --mount=type=cache,target=/build/target,sharing=locked \
    touch src/lib.rs src/main.rs crates/clmul/src/lib.rs crates/mpz-fields/src/lib.rs \
    && cargo build --release --locked --features postgres --bin noldor \
    && strip -o /build/noldor /build/target/release/noldor \
    && /build/noldor verifier --help >/dev/null

# Minimal non-root runtime image (zero shell, zero SSH, zero cloud SDKs).
# Pin to `gcr.io/distroless/cc-debian12:nonroot@sha256:...` for reproducible enclave measurements.
FROM gcr.io/distroless/cc-debian12:nonroot

COPY --from=builder /build/noldor /usr/local/bin/noldor

EXPOSE 7443

USER nonroot:nonroot
ENTRYPOINT ["/usr/local/bin/noldor"]
# `--ephemeral-key` prints the verifier's dual-PQ public key JSON on startup for
# `--verifier-pubkey` pinning.
CMD ["verifier", "--ephemeral-key", "--summary-only", "--listen", "0.0.0.0:7443"]
