//! Prints the built-in demo scene as JSON.
//!
//! `cargo run --example export_demo > scenes/demo.json`

fn main() {
    let scene = renderer::scene::Scene::with_demo_objects();
    match scene.to_json_string() {
        Ok(json) => println!("{json}"),
        Err(err) => {
            eprintln!("failed to serialise demo scene: {err}");
            std::process::exit(1);
        }
    }
}
