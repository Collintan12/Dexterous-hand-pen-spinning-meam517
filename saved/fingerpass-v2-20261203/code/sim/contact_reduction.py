"""Fixed-shape GPU reduction of PhysX contact buffers, without host count reads."""
import torch


def deepest_penetration(separations, counts, starts):
    """Return deepest contact per env across sensors.

    separations: (sensors, buffer_capacity); counts/starts: (sensors, envs).
    The buffer may have gaps, and a single env can use more than the average
    capacity per env. Do not assume a fixed maximum contact count per env.
    """
    sensors, capacity = separations.shape
    envs = counts.shape[1]
    result = separations.new_zeros((sensors, envs))
    if capacity == 0:
        return result.amax(0)
    counts, starts = counts.long(), starts.long()
    ends = counts.cumsum(1)
    slots = torch.arange(capacity, device=separations.device).expand(sensors, -1).contiguous()
    owners = torch.searchsorted(ends, slots, right=True).clamp(max=envs - 1)
    offsets = slots - (ends - counts).gather(1, owners)
    valid = slots < ends[:, -1:]
    source = torch.where(valid, starts.gather(1, owners) + offsets, 0)
    values = torch.where(valid, (-separations.gather(1, source)).clamp(min=0), 0)
    result.scatter_reduce_(1, owners, values, reduce="amax")
    return result.amax(0)
