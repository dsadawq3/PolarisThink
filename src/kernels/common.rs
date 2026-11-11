use wgpu::ComputePass;

pub fn dispatch_1d_safe(pass: &mut ComputePass, total_elements: usize) {
    let total_groups = total_elements.div_ceil(64) as u32;
    let gx = total_groups.min(32768);
    let gy = total_groups.div_ceil(32768);
    pass.dispatch_workgroups(gx, gy, 1);
}
