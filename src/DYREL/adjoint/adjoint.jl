# The adjoint of the 2D variational DYREL solver, included by the CPU and GPU `JustRelax2D`
# modules. It is separate from the forward implementation so that Enzyme only has to
# differentiate pointwise stencil operations. `constructors_adjoint.jl` is in `common.jl`.
include("adjoint_solver_utils.jl")
include("adjoint_linear_solver.jl")
include("Enzyme_pointwise.jl")
include("Enzyme_kernels.jl")
include("Enzyme_boundary_kernel.jl")
include("Enzyme_gradients_kernels.jl")
include("sensitivity_utils.jl")
include("sensitivities_adjoint.jl")
include("objective_function.jl")
include("solver_adjoint.jl")
