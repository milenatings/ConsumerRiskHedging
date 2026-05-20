"""
    optimal_social_planner!(mod, agents, data, global_AF_dict, is_risk, EOM)

Build and solve one welfare maximization: one risk-averse objective, all consumer and
generator constraints, no contract markets. Uses data from define_social_planner_parameters!.

Dual recovery (TU Delft / Jafarinejad social_planner pattern, adapted for quadratic gen cost):
  1. Solve convex QCP.
  2. **Before any `fix`**, snapshot all `value(...)` used below.
  3. Fix **consumer** dispatch / storage / BTM capacities and **generator nameplate** ``cap_gen``
     at the QCP optimum (analogue of fixing elastic ``demand_var_keys`` only).
  4. Delete quadratic ``sw_aux ≤ system_welfare`` epigraph; replace with a **linear** epigraph:
     ``sw_aux ≤`` (constant consumer welfare at optimum) ``+`` (affine linearization of
     generator variable cost in ``g_gen`` at ``ĝ``) ``-`` ``IC·\\hat{cap}``.
  5. If CVaR is on, keep **linear** tail constraints ``α - sw_aux ≤ u`` (same algebraic form;
     delete & re-add so Gurobi sees an LP).
  6. **Keep the original risk-adjusted objective**; re-solve LP; read ``market_balance`` duals.
  7. Restore QC epigraph, CVaR QC links, and unfix variables after saving.
"""

# Variables whose welfare contains d_ELA^2 (must be fixed before LP re-solve).
const DEMAND_QUADRATIC_VAR_KEYS = (:d_ELA,)

# Consumer time-series in market balance (fixed at QCP optimum so LP duals attach to g_gen).
const MARKET_COUPLING_VAR_KEYS = (:d_ELA, :d_VOLL, :gpv, :ch, :dis, :w_off_p, :w_inj_p, :e)

# Capacity / investment — consumer-side (fixed during dual recovery; analogue of locking demand).
const CONSUMER_CAPACITY_VAR_KEYS = (:pv_cap, :storage_cap, :inverter_cap_s, :inverter_cap_pv)


function _collect_planner_var_refs(var_dict::Dict, key::Symbol, agents::Dict)
    refs = JuMP.VariableRef[]
    if key == :cap_gen
        for r in agents[:Gen]
            push!(refs, var_dict[key][r])
        end
    elseif key in CONSUMER_CAPACITY_VAR_KEYS
        for c in agents[:Cons]
            push!(refs, var_dict[key][c])
        end
    elseif key in union(DEMAND_QUADRATIC_VAR_KEYS, MARKET_COUPLING_VAR_KEYS) || key == :g_gen
        agent_set = key == :g_gen ? agents[:Gen] : agents[:Cons]
        for id in agent_set
            push!(refs, var_dict[key][id]...)
        end
    end
    return refs
end

"""Linear tangent to weighted quadratic gen variable cost at QCP optimum ``ĝ``."""
function _linearized_gen_var_cost_expr(
    mod::Model,
    g_var,
    A_r::Float64,
    B_rjy::Float64,
    g_hat::Float64,
    W_jd::Float64,
)
    return W_jd * ((A_r * g_hat + B_rjy) * g_var - (A_r / 2) * g_hat^2)
end

"""
    _dual_recovery_fix_tuples_before_fix!(mod, agents)

Return ``(VariableRef, value)`` for every primal we lock — **snapshot `value` before `fix`**.
Analogue of fixing `demand_var_keys` plus BTM capacities and `cap_gen`; ``g_gen`` stays free.
"""
function _dual_recovery_fix_tuples_before_fix!(mod::Model, agents::Dict)
    var_dict = mod.ext[:variables]
    key_order::Vector{Symbol} = vcat(
        collect(DEMAND_QUADRATIC_VAR_KEYS),
        collect(MARKET_COUPLING_VAR_KEYS),
        collect(CONSUMER_CAPACITY_VAR_KEYS),
        [:cap_gen],
    )
    tuples = Tuple{JuMP.VariableRef, Float64}[]
    seen = Set{JuMP.VariableRef}()
    for key in key_order
        for v in _collect_planner_var_refs(var_dict, key, agents)
            if !(v in seen)
                push!(tuples, (v, value(v)))
                push!(seen, v)
            end
        end
    end
    return tuples
end

"""
    recover_social_planner_market_duals!(mod, agents)

TU Delft-style dual recovery (Jafarinejad `social_planner.jl`): fix elastic / consumer
quantities and capacities, replace the quadratic welfare epigraph with a **linear** upper
bound (constant evaluated consumer wedge + tangent linearization of quadratic gen costs in
``g_gen``), keep CVaR and the **original** risk-adjusted objective, re-solve LP, read balance duals.
"""
function recover_social_planner_market_duals!(mod::Model, agents::Dict)
    state = mod.ext[:planner_state]
    var_dict = mod.ext[:variables]
    JH = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]
    JY = mod.ext[:sets][:JY]
    β = mod.ext[:parameters][:β]
    γ = mod.ext[:parameters][:γ]
    W = mod.ext[:parameters][:W]
    planner = mod.ext[:planner]
    gens_param = planner[:generators]
    A_r = gens_param[:A]
    B_r = gens_param[:B]
    IC_r = gens_param[:IC]
    g_gen = var_dict[:g_gen]
    cap_gen = var_dict[:cap_gen]
    cons_welfare = state[:cons_welfare]
    sw_aux = state[:sw_aux]

    epigraph_refs = state[:epigraph_refs]
    market_balance = mod.ext[:constraints][:market_balance]
    use_cvar = state[:use_cvar]

    # Phase A: snapshot — first `fix` invalidates primal cache (cf. TU Delft Phase A commentary).
    vars_and_vals = _dual_recovery_fix_tuples_before_fix!(mod, agents)
    primal_snapshot =
        Dict{JuMP.VariableRef, Float64}(v => val for (v, val) in vars_and_vals)
    # Dispatch stays free during recovery; still snapshot for diagnostics if LP fails.
    for r in agents[:Gen], jh in JH, jd in JD, jy in JY
        gv = var_dict[:g_gen][r][jh, jd, jy]
        primal_snapshot[gv] = value(gv)
    end

    demand_welfare_const = Dict{Int, Float64}()
    gen_invest_const = Dict{Int, Float64}()
    g_hat = Dict{Tuple{String, Int, Int, Int}, Float64}()
    cap_hat = Dict{String, Float64}()
    for r in agents[:Gen]
        cap_hat[r] = value(cap_gen[r])
    end
    for jy in JY
        demand_welfare_const[jy] =
            sum(value(cons_welfare[c][jy]) for c in agents[:Cons])
        gen_invest_const[jy] = -sum(IC_r[r] * cap_hat[r] for r in agents[:Gen])
    end
    for r in agents[:Gen], jy in JY, jd in JD, jh in JH
        g_hat[(r, jh, jd, jy)] = value(g_gen[r][jh, jd, jy])
    end

    fixed_vars = JuMP.VariableRef[]
    for (v, val) in vars_and_vals
        fix(v, val; force = true)
        push!(fixed_vars, v)
    end

    for jy in JY
        delete(mod, epigraph_refs[jy])
    end
    unregister(mod, :social_welfare_epigraph)

    gen_var_welfare_linear = Dict{String, Any}()
    for r in agents[:Gen]
        gen_var_welfare_linear[r] = @expression(
            mod,
            [jy in JY],
            -sum(
                _linearized_gen_var_cost_expr(
                    mod,
                    g_gen[r][jh, jd, jy],
                    A_r[r],
                    B_r[r][jy],
                    g_hat[(r, jh, jd, jy)],
                    W[jd, jy],
                )
                for jh in JH, jd in JD
            ),
        )
    end

    epigraph_lp = @constraint(
        mod,
        social_welfare_epigraph_lp[jy in JY],
        sw_aux[jy] <=
        demand_welfare_const[jy] + gen_invest_const[jy] +
        sum(gen_var_welfare_linear[r][jy] for r in agents[:Gen]),
    )

    if use_cvar
        cvar_refs = state[:cvar_refs]
        for jy in JY
            delete(mod, cvar_refs[jy])
        end
        unregister(mod, :cvar_tail_system)
        cvar_lp = @constraint(
            mod,
            cvar_tail_system_lp[jy in JY],
            state[:alpha_var] - sw_aux[jy] <= state[:u_var][jy],
        )
        state[:cvar_lp_refs] = cvar_lp
    end

    println(
        "Dual recovery (TU Delft layout): locked $(length(fixed_vars)) primals; ",
        "LP re-solve with linear epigraph (+ CVaR) for market_balance duals...",
    )
    set_optimizer_attribute(mod, "QCPDual", 0)
    optimize!(mod)

    lp_status = termination_status(mod)
    if lp_status != MOI.OPTIMAL
        max_imbalance = 0.0
        system_demand = mod.ext[:system_demand]
        snap = primal_snapshot
        for jh in JH, jd in JD, jy in JY
            gen_side = sum(snap[var_dict[:g_gen][r][jh, jd, jy]] for r in agents[:Gen])
            rhs = system_demand[jh, jd, jy]
            for c in agents[:Cons]
                rhs +=
                    snap[var_dict[:d_ELA][c][jh, jd, jy]] +
                    snap[var_dict[:d_VOLL][c][jh, jd, jy]] -
                    snap[var_dict[:gpv][c][jh, jd, jy]] -
                    snap[var_dict[:dis][c][jh, jd, jy]] +
                    snap[var_dict[:ch][c][jh, jd, jy]]
            end
            max_imbalance = max(max_imbalance, abs(gen_side - rhs))
        end
        error(
            "LP dual-recovery failed with status $lp_status (β=$β γ=$γ). " *
            "QCP primal market imbalance (max over hours): $(max_imbalance).",
        )
    end

    mod.ext[:duals] = Dict(
        :market_balance => Dict{Tuple{Int, Int, Int}, Float64}(
            (jh, jd, jy) => dual(market_balance[jh, jd, jy]) for jh in JH, jd in JD, jy in JY
        ),
    )
    state[:lp_recovery] = Dict(
        :fixed_vars => fixed_vars,
        :epigraph_lp => epigraph_lp,
        :use_cvar => use_cvar,
    )
    return mod
end

"""Restore QCP epigraph and unfix primals after dual recovery (call after saving results)."""
function restore_social_planner_qcp_form!(mod::Model)
    state = mod.ext[:planner_state]
    lp_info = get(state, :lp_recovery, nothing)
    lp_info === nothing && return mod

    system_welfare = state[:system_welfare]
    sw_aux = state[:sw_aux]
    JY = mod.ext[:sets][:JY]

    for v in lp_info[:fixed_vars]
        unfix(v)
    end

    if haskey(lp_info, :epigraph_lp)
        lp_epigraph = lp_info[:epigraph_lp]
        for jy in JY
            delete(mod, lp_epigraph[jy])
        end
        unregister(mod, :social_welfare_epigraph_lp)
    end

    if lp_info[:use_cvar]
        cvar_lp = mod[:cvar_tail_system_lp]
        for jy in JY
            delete(mod, cvar_lp[jy])
        end
        unregister(mod, :cvar_tail_system_lp)
        cvar_refs = @constraint(mod, cvar_tail_system[jy in JY],
            state[:alpha_var] - sw_aux[jy] <= state[:u_var][jy]
        )
        state[:cvar_refs] = cvar_refs
    end

    epigraph_restored = @constraint(mod, social_welfare_epigraph[jy in JY], sw_aux[jy] <= system_welfare[jy])
    state[:epigraph_refs] = epigraph_restored

    delete!(state, :lp_recovery)

    set_optimizer_attribute(mod, "QCPDual", 1)
    return mod
end

function optimal_social_planner!(
    mod::Model,
    agents::Dict,
    data::Dict,
    global_AF_dict::Dict,
    is_risk::Bool,
    EOM::Dict,
)
    println("Building optimal social planner (single welfare maximization)...")

    JH = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]
    JY = mod.ext[:sets][:JY]
    P = mod.ext[:parameters][:P]
    W = mod.ext[:parameters][:W]
    γ = mod.ext[:parameters][:γ]
    β = mod.ext[:parameters][:β]
    planner = mod.ext[:planner]
    cons = planner[:consumers]
    gens = planner[:generators]
    system_demand = EOM["D"]

    # ---------- Variables ----------
    g_gen = Dict{String,Any}()
    cap_gen = Dict{String,Any}()
    for r in agents[:Gen]
        g_gen[r] = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="g_" * r)
        cap_gen[r] = @variable(mod, lower_bound=0, base_name="cap_" * r)
    end

    gpv = Dict{String,Any}()
    ch = Dict{String,Any}()
    dis = Dict{String,Any}()
    e = Dict{String,Any}()
    d_ELA = Dict{String,Any}()
    d_VOLL = Dict{String,Any}()
    w_off_p = Dict{String,Any}()
    w_inj_p = Dict{String,Any}()
    storage_cap = Dict{String,Any}()
    inverter_cap_s = Dict{String,Any}()
    inverter_cap_pv = Dict{String,Any}()
    pv_cap = Dict{String,Any}()

    for c in agents[:Cons]
        gpv[c] = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="gpv_" * c)
        ch[c] = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="ch_" * c)
        dis[c] = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="dis_" * c)
        e[c] = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="e_" * c)
        d_ELA[c] = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="dela_" * c)
        d_VOLL[c] = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="dvoll_" * c)
        w_off_p[c] = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="w_off_" * c)
        w_inj_p[c] = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="w_inj_" * c)
        storage_cap[c] = @variable(mod, lower_bound=0, base_name="storage_cap_" * c)
        inverter_cap_s[c] = @variable(mod, lower_bound=0, base_name="inv_s_" * c)
        inverter_cap_pv[c] = @variable(mod, lower_bound=0, base_name="inv_pv_" * c)
        pv_cap[c] = @variable(mod, lower_bound=0, base_name="pv_cap_" * c)
    end

    use_cvar = is_risk && (1 - γ) > 1e-10
    α = nothing
    u = nothing
    if use_cvar
        α = @variable(mod, base_name="VaR_system")
        u = @variable(mod, [jy=JY], lower_bound=0, base_name="tail_welfare_system")
    end

    sw_aux = @variable(mod, [jy=JY], base_name="sw_aux")

    # ---------- Generator constraints ----------
    for r in agents[:Gen]
        AF_r = gens[:AF][r]
        @constraint(mod, [jh=JH, jd=JD, jy=JY], g_gen[r][jh, jd, jy] <= AF_r[jh, jd, jy] * cap_gen[r])
        @constraint(mod, cap_gen[r] <= gens[:C][r])
    end

    # ---------- Consumer constraints ----------
    d_ELA_max = cons[:d_ELA_max]
    d_VOLL_max = cons[:d_VOLL_max]
    PV_AF_c = cons[:PV_AF]
    PV_cap_max_c = cons[:PV_cap_max]
    Storage_cap_max_c = cons[:Storage_cap_max]

    for c in agents[:Cons]
        @constraint(mod, [jh=JH, jd=JD, jy=JY], d_ELA[c][jh, jd, jy] <= d_ELA_max[c][jh, jd, jy])
        @constraint(mod, [jh=JH, jd=JD, jy=JY], d_VOLL[c][jh, jd, jy] <= d_VOLL_max[c][jh, jd, jy])
        @constraint(mod, [jh=JH, jd=JD, jy=JY], gpv[c][jh, jd, jy] <= PV_AF_c[c][jh, jd, jy] * pv_cap[c])
        @constraint(mod, [jh=JH, jd=JD, jy=JY], gpv[c][jh, jd, jy] <= inverter_cap_pv[c])
        @constraint(mod, pv_cap[c] <= PV_cap_max_c[c])
        @constraint(mod, storage_cap[c] <= Storage_cap_max_c[c])
        Decay = cons[:Decay][c]
        EC = cons[:EC][c]
        ED = cons[:ED][c]
        @constraint(mod, [jd=JD, jy=JY], e[c][1, jd, jy] == storage_cap[c] / 2)
        @constraint(mod, [jd=JD, jy=JY], e[c][last(JH), jd, jy] == storage_cap[c] / 2)
        @constraint(mod, [jd=JD, jy=JY, t in JH[2:end]], e[c][t, jd, jy] == Decay * e[c][t-1, jd, jy] + ch[c][t, jd, jy] * EC - dis[c][t, jd, jy] / ED)
        @constraint(mod, [jh=JH, jd=JD, jy=JY], e[c][jh, jd, jy] <= storage_cap[c])
        @constraint(mod, [jh=JH, jd=JD, jy=JY], ch[c][jh, jd, jy] <= inverter_cap_s[c])
        @constraint(mod, [jh=JH, jd=JD, jy=JY], dis[c][jh, jd, jy] <= inverter_cap_s[c])
        @constraint(mod, storage_cap[c] >= inverter_cap_s[c])
        @constraint(mod, [jh=JH, jd=JD, jy=JY],
            d_ELA[c][jh, jd, jy] + d_VOLL[c][jh, jd, jy] - gpv[c][jh, jd, jy] + ch[c][jh, jd, jy] - dis[c][jh, jd, jy] == w_off_p[c][jh, jd, jy] - w_inj_p[c][jh, jd, jy])
        @constraint(mod, [jh=JH, jd=JD, jy=JY], w_off_p[c][jh, jd, jy] <= cons[:wwith][c])
        @constraint(mod, [jh=JH, jd=JD, jy=JY], w_inj_p[c][jh, jd, jy] <= cons[:winj][c])
    end

    market_balance = @constraint(mod, [jh=JH, jd=JD, jy=JY],
        sum(g_gen[r][jh, jd, jy] for r in agents[:Gen]) ==
        system_demand[jh, jd, jy] +
        sum(d_ELA[c][jh, jd, jy] + d_VOLL[c][jh, jd, jy] - gpv[c][jh, jd, jy] - dis[c][jh, jd, jy] + ch[c][jh, jd, jy] for c in agents[:Cons])
    )

    # ---------- Welfare expressions ----------
    VOLL_c = cons[:VOLL]
    cons_welfare = Dict{String,Any}()
    for c in agents[:Cons]
        d_ela_max_c = d_ELA_max[c]
        cons_welfare[c] = @expression(mod, [jy=JY],
            sum(W[jd, jy] * (
                VOLL_c[c] * (d_ELA[c][jh, jd, jy] + d_VOLL[c][jh, jd, jy]) -
                (VOLL_c[c] / max(1e-12, 2 * d_ela_max_c[jh, jd, jy])) * d_ELA[c][jh, jd, jy]^2
            ) for jh in JH, jd in JD)
            - pv_cap[c] * cons[:ICpv][c]
            - storage_cap[c] * cons[:ICs][c]
            - inverter_cap_s[c] * cons[:ICinvs][c]
            - inverter_cap_pv[c] * cons[:ICinvpv][c]
        )
    end

    A_r = gens[:A]
    B_r = gens[:B]
    IC_r = gens[:IC]
    gen_cost = Dict{String,Any}()
    for r in agents[:Gen]
        gen_cost[r] = @expression(mod, [jy=JY],
            sum(W[jd, jy] * (
                (A_r[r] / 2) * g_gen[r][jh, jd, jy]^2 + B_r[r][jy] * g_gen[r][jh, jd, jy]
            ) for jh in JH, jd in JD)
            + IC_r[r] * cap_gen[r]
        )
    end

    system_welfare = @expression(mod, [jy=JY],
        sum(cons_welfare[c][jy] for c in agents[:Cons]) -
        sum(gen_cost[r][jy] for r in agents[:Gen])
    )

    epigraph_refs = @constraint(mod, social_welfare_epigraph[jy=JY], sw_aux[jy] <= system_welfare[jy])

    cvar_refs = nothing
    if use_cvar
        CVAR = @expression(mod, α - (1 / β) * sum(P[jy] * u[jy] for jy in JY))
        @objective(mod, Max, γ * sum(P[jy] * sw_aux[jy] for jy in JY) + (1 - γ) * CVAR)
        cvar_refs = @constraint(mod, cvar_tail_system[jy=JY], α - sw_aux[jy] <= u[jy])
    else
        @objective(mod, Max, sum(P[jy] * sw_aux[jy] for jy in JY))
    end

    mod.ext[:variables] = Dict(
        :g_gen => g_gen, :cap_gen => cap_gen,
        :gpv => gpv, :ch => ch, :dis => dis, :e => e,
        :d_ELA => d_ELA, :d_VOLL => d_VOLL,
        :w_off_p => w_off_p, :w_inj_p => w_inj_p,
        :storage_cap => storage_cap, :inverter_cap_s => inverter_cap_s,
        :inverter_cap_pv => inverter_cap_pv, :pv_cap => pv_cap,
    )
    mod.ext[:constraints] = Dict(:market_balance => market_balance)
    mod.ext[:system_demand] = system_demand
    mod.ext[:expressions] = Dict(:system_welfare => system_welfare, :sw_aux => sw_aux)
    mod.ext[:planner_state] = Dict(
        :sw_aux => sw_aux,
        :system_welfare => system_welfare,
        :cons_welfare => cons_welfare,
        :gen_cost => gen_cost,
        :epigraph_refs => epigraph_refs,
        :cvar_refs => cvar_refs,
        :alpha_var => α,
        :u_var => u,
        :use_cvar => use_cvar,
        :demand_var_keys => collect(DEMAND_QUADRATIC_VAR_KEYS),
        :dual_recovery_fixed_key_union => vcat(
            collect(DEMAND_QUADRATIC_VAR_KEYS),
            collect(MARKET_COUPLING_VAR_KEYS),
            collect(CONSUMER_CAPACITY_VAR_KEYS),
            [:cap_gen],
        ),
    )

    println("Solving optimal social planner (QCP)...")
    set_optimizer_attribute(mod, "NumericFocus", 1)
    optimize!(mod)

    qcp_status = termination_status(mod)
    if qcp_status != MOI.OPTIMAL && qcp_status != MOI.LOCALLY_SOLVED
        error("Social planner QCP solve failed (status: $qcp_status).")
    end
    println("QCP solved with status $qcp_status.")
    mod.ext[:qcp_status] = qcp_status
    mod.ext[:qcp_objective_value] = objective_value(mod)

    recover_social_planner_market_duals!(mod, agents)
    println("LP dual recovery complete; market_balance duals stored in mod.ext[:duals].")

    return mod
end
