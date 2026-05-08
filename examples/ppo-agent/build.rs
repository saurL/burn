fn main() {
    println!(
        "cargo:rustc-link-search=native=C:\\Program Files\\AMD\\ROCm\\7.1\\lib"
    );

    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-link-lib=dylib=hiprtc");
}