import jax
from folx import register_function, wrap_forward_laplacian

jax.config.update("jax_enable_x64", True)

# The derivative of tanh is the primitive one_minus_square in this JAX version. folx has no rule for it and would
# fall back to a dense Hessian, so register it as an elementwise function (as folx does for tanh itself).
register_function(jax.lax.one_minus_square_p, wrap_forward_laplacian(jax.lax.one_minus_square, in_axes=()))
