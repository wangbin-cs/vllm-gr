// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

fn main() {
    #[cfg(feature = "gr-batcher")]
    {
        let dir = "../../../vllm_gr/entrypoints/grpc/proto";
        println!("cargo:rerun-if-changed={dir}");
        tonic_prost_build::configure()
            .build_client(false)
            .generate_default_stubs(true)
            .include_file("gr_proto.rs")
            .compile_protos(&[format!("{dir}/vllm_engine.proto")], &[dir.to_owned()])
            .expect("compile GR gRPC protocol");
    }
}
