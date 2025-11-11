import torch 
import numpy as np

def edm_sampler_emb(
    net,
    latents,
    day_of_year,
    second_of_day,
    lon,
    condition = None,
    randn_like=torch.randn_like,
    num_steps=18,
    sigma_min=0.002,
    sigma_max=80,
    rho=7,
    S_churn=0,
    S_min=0,
    S_max=float("inf"),
    S_noise=1,
):
    # Adjust noise levels based on what's supported by the network.
    sigma_min = sigma_min
    sigma_max = sigma_max

    with torch.no_grad():

        # Time step discretization.
        step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
        t_steps = (
            sigma_max ** (1 / rho)
            + step_indices
            / (num_steps - 1)
            * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
        ) ** rho
        t_steps = torch.cat(
            [net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])]
        )  # t_N = 0

        time_frames = latents.shape[1]
    
        # Main sampling loop.
        x_next = latents.to(torch.float64) * t_steps[0]
        for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):  # 0, ..., N-1
            x_cur = x_next
    
            # Increase noise temporarily.
            gamma = (
                min(S_churn / num_steps, np.sqrt(2) - 1) if S_min <= t_cur <= S_max else 0
            )
            t_hat = net.round_sigma(t_cur + gamma * t_cur)
            x_hat = x_cur + (t_hat**2 - t_cur**2).sqrt() * S_noise * randn_like(x_cur)
    
            # Euler step.
            denoised = net(
                x_hat, 
                sigma=t_hat.unsqueeze(0).repeat(x_hat.shape[0],time_frames), 
                day_of_year = day_of_year, 
                second_of_day = second_of_day, 
                lon = lon,  
                condition = None, 
                class_labels = condition
            ).to(torch.float32)
            d_cur = (x_hat - denoised) / t_hat
            x_next = x_hat + (t_next - t_hat) * d_cur
    
            # Apply 2nd order correction.
            if i < num_steps - 1:
                denoised = net(
                    x_next, 
                    sigma=t_next.unsqueeze(0).repeat(x_hat.shape[0],time_frames), 
                    day_of_year = day_of_year, 
                    second_of_day = second_of_day, 
                    lon = lon, 
                    condition = None, 
                    class_labels = condition
                ).to(torch.float32)
                d_prime = (x_next - denoised) / t_next
                x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)

    return x_next