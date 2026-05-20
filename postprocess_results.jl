# =============================================================================
# postprocess_results.jl — launcher for Python post-processing (seaborn)
# =============================================================================
# Plots and tables are produced by postprocess_results.py → Results/<subdir>/postprocessed/
#
#   pip install -r requirements-postprocess.txt
#   julia postprocess_results.jl
#   # or: python postprocess_results.py
# =============================================================================

const _script_dir = @__DIR__
const _py = Sys.which("python")
const _py3 = Sys.which("python3")
const python_exe = _py !== nothing ? _py : (_py3 !== nothing ? _py3 : "python")
const py_script = joinpath(_script_dir, "postprocess_results.py")

if !isfile(py_script)
    error("Missing $py_script")
end

env = copy(ENV)
haskey(env, "COPY_ADMM_HOME") || (env["COPY_ADMM_HOME"] = _script_dir)

println("Running Python post-processing: ", py_script)
run(Cmd([python_exe, py_script]; env=env, dir=_script_dir))
