"""Receiver-independent reduction of the original masked reliability features."""


def reliability(x):
    # [batch,5,C,length,feature] index 3 is eight observations.
    a = x[..., 3, :]
    z = (
        a[..., 2]
        * (a[..., 3] * 1.5).clamp(max=1)
        * (3 * a[..., 5]).clamp(max=1)
        * (1 - a[..., 4]).relu()
        * a[..., 8]
    )
    v = z.mean(1)
    return v.topk((v.shape[1] + 3) // 4, dim=1).values.mean(1).sqrt()
