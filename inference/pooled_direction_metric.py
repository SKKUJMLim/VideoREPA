"""Experimental log-volume of a unit-direction pooled feature, CPU diagnostics.

phi = P((pooled - beta) / gamma) / ||P((pooled - beta) / gamma)||,
P = I - 11.T/d. This nonlinear feature map has d-2 tangent dimensions.
It is not the original JEPA-SCORE, a Gaussianity guarantee, or a physics reward.
"""
import torch


def complement(normal):
    n = normal.double().flatten()
    if len(n) < 2 or not torch.isfinite(n).all() or n.norm() <= 0:
        raise ValueError('Require a finite nonzero normal')
    n = n / n.norm()
    v = n.clone()
    v[0] += 1 if n[0] >= 0 else -1
    v = v / v.norm()
    return (torch.eye(len(n), dtype=n.dtype, device=n.device) - 2*v[:,None]*v[None,:])[:,1:]


def direction_gram(gram, pooled, gamma, beta):
    """Restrict J_phi J_phi.T to its tangent space, without differentiating a basis."""
    g = gram.double()
    y, scale, offset = [a.double().flatten().to(g.device) for a in (pooled, gamma, beta)]
    d = len(y)
    if d < 3 or g.shape != (d,d) or scale.shape != y.shape or offset.shape != y.shape:
        raise ValueError('Incompatible feature/Gram dimensions')
    if not all(torch.isfinite(a).all() for a in (g,y,scale,offset)) or (scale == 0).any():
        raise ValueError('Nonfinite input or noninvertible affine scale')
    z_raw = (y-offset)/scale
    z = z_raw-z_raw.mean()
    radius = z.norm()
    if radius <= 1e-12:
        raise ValueError('Unit direction undefined at zero pooled radius')
    q = complement(torch.ones_like(y))
    tangent = q @ complement(q.T @ z)
    # tangent is an orthonormal frame used only to measure the ambient
    # derivative's non-null spectrum; it is not part of phi's definition.
    affine_gram = ((g+g.T)/2) / scale[:,None] / scale[None,:]
    reduced = tangent.T @ affine_gram @ tangent / radius.square()
    # Use the pre-projection scale too: a nearly pure radial Gram can leave
    # only cancellation error after projection. Its tiny residual norm must
    # not be mistaken for an accurately resolved non-null spectrum.
    bound = float(affine_gram.norm()/radius.square()) * torch.finfo(torch.float64).eps * d * 10
    return (reduced+reduced.T)/2, dict(radius=float(radius),
        removed_constant_component=float(z_raw.mean().abs()), dimension=d-2,
        numerical_bound=bound)


def direction_energy(gram, pooled, gamma, beta, eps=1e-6):
    if not 0 < eps < float('inf'):
        raise ValueError('Require a finite positive singular floor')
    reduced, metadata = direction_gram(gram, pooled, gamma, beta)
    eigen = torch.linalg.eigvalsh(reduced)
    bound = metadata['numerical_bound']
    if not torch.isfinite(eigen).all() or float(eigen[0]) <= bound:
        raise FloatingPointError('Unresolved unit-direction tangent spectrum')
    singular = eigen.sqrt()
    return dict(**metadata, energy=float(-singular.clamp_min(eps).log().sum()),
        singular_min=float(singular[0]), singular_max=float(singular[-1]),
        clipped_count=int((singular < eps).sum()))
