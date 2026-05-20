function solve_consumer_agent_EOM!(mod::Model, consumer_id::String, is_risk::Bool)
    set_optimizer_attribute(mod, "OutputFlag", 0)

    # Sets
    JH = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]
    JY = mod.ext[:sets][:JY]

    # Time series
    d_ELA_max = mod.ext[:timeseries][:d_ELA_max]
    d_VOLL_max = mod.ext[:timeseries][:d_VOLL_max]
    PV_AF = mod.ext[:timeseries][:PV_AF]

    # Parameters
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    g_bar       = mod.ext[:parameters][:g_bar] 
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 
    ICpv = mod.ext[:parameters][:ICpv] 
    PV_cap_max = mod.ext[:parameters][:PV_cap_max] 
    ICs = mod.ext[:parameters][:ICs] 
    Storage_cap_max = mod.ext[:parameters][:Storage_cap_max] 
    ICinvs = mod.ext[:parameters][:ICinvs] 
    ICinvpv = mod.ext[:parameters][:ICinvpv] 
    EC = mod.ext[:parameters][:EC] 
    ED = mod.ext[:parameters][:ED]   
    Decay = mod.ext[:parameters][:Decay] 
    VOLL = mod.ext[:parameters][:VOLL]            
    wwith = mod.ext[:parameters][:wwith]                                   
    winj = mod.ext[:parameters][:winj]      
    γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
    β           = mod.ext[:parameters][:β] # risk aversion parametrization   
    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]                              

    # Variables
    g = mod.ext[:variables][:g]
    pv_cap = mod.ext[:variables][:pv_cap]
    gpv = mod.ext[:variables][:gpv]
    storage_cap = mod.ext[:variables][:storage_cap]
    inverter_cap_s = mod.ext[:variables][:inverter_cap_s]
    inverter_cap_pv = mod.ext[:variables][:inverter_cap_pv]
    ch = mod.ext[:variables][:ch]
    dis = mod.ext[:variables][:dis]
    e = mod.ext[:variables][:e]
    d_ELA = mod.ext[:variables][:d_ELA]
    d_VOLL = mod.ext[:variables][:d_VOLL]
    w_off_p = mod.ext[:variables][:w_off_p]
    w_inj_p = mod.ext[:variables][:w_inj_p]

    
    profit_EOM = mod.ext[:expressions][:profit] = @expression(mod, [jy = JY], sum(W[jd, jy] * (
                VOLL * (d_VOLL[jh, jd, jy] + d_ELA[jh, jd, jy])
                -(d_ELA[jh, jd, jy]^2 * VOLL) / max(1e-6, 2 * d_ELA_max[jh, jd, jy])
                + λ_EOM[jh, jd, jy] * g[jh, jd, jy]
            ) for jh in JH, jd in JD)
            
            - pv_cap * ICpv
            - storage_cap * ICs
            - inverter_cap_s * ICinvs
            - inverter_cap_pv * ICinvpv
    ) 
    
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))


    if is_risk
                    # Risk-related variables and expressions
        α = mod.ext[:variables][:α]
        u = mod.ext[:variables][:u]
        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
            α - ((1/β) * sum(P[jy] * u[jy] for jy in JY)))

        
        mod.ext[:objective] = @objective(mod, Max,
            γ * sum(P[jy] * profit_EOM[jy] for jy in JY) + (1 - γ) * CVAR
            - penalty_EOM
        )
        if γ < 1
            for jy in JY
                delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
            end

            
            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
            α - profit_EOM[jy] <= u[jy] )
        end
        #end

    else
        # Objective
        mod.ext[:objective] = @objective(mod, Max,
            + sum(P[jy] * profit_EOM[jy] for jy in JY)
            - penalty_EOM
        )
    end

    optimize!(mod)
    #=
    println("Termination status Consumer: ", termination_status(mod))
    println("Primal status: ", primal_status(mod))
    println("Dual status: ", dual_status(mod))
     =#
    return mod
end


function solve_consumer_agent_CfD!(mod::Model, consumer_id::String, is_risk::Bool)
    # Sets
    JH = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]
    JY = mod.ext[:sets][:JY]
    CfD_PAIRS = mod.ext[:sets][:CfD_PAIRS]
    local_CfD_PAIRS = [(c, g) for (c, g) in CfD_PAIRS if c == consumer_id]

    # Time series
    d_ELA_max = mod.ext[:timeseries][:d_ELA_max]
    d_VOLL_max = mod.ext[:timeseries][:d_VOLL_max]
    PV_AF = mod.ext[:timeseries][:PV_AF]
    CfD_AF = mod.ext[:timeseries][:CfD_AF]

    # Parameters
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    g_bar       = mod.ext[:parameters][:g_bar] 
    g_bar_CfD   = mod.ext[:parameters][:g_bar_CfD] 
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 
    ρ_CfD       = mod.ext[:parameters][:ρ_CfD] 
    ICpv = mod.ext[:parameters][:ICpv] 
    PV_cap_max = mod.ext[:parameters][:PV_cap_max] 
    ICs = mod.ext[:parameters][:ICs] 
    Storage_cap_max = mod.ext[:parameters][:Storage_cap_max] 
    ICinvs = mod.ext[:parameters][:ICinvs] 
    ICinvpv = mod.ext[:parameters][:ICinvpv] 
    EC = mod.ext[:parameters][:EC] 
    ED = mod.ext[:parameters][:ED]   
    Decay = mod.ext[:parameters][:Decay] 
    VOLL = mod.ext[:parameters][:VOLL]            
    wwith = mod.ext[:parameters][:wwith]                                   
    winj = mod.ext[:parameters][:winj]      
    γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
    β           = mod.ext[:parameters][:β] # risk aversion parametrization   
    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]                              

    # Variables
    g = mod.ext[:variables][:g]
    pv_cap = mod.ext[:variables][:pv_cap]
    gpv = mod.ext[:variables][:gpv]
    storage_cap = mod.ext[:variables][:storage_cap]
    inverter_cap_s = mod.ext[:variables][:inverter_cap_s]
    inverter_cap_pv = mod.ext[:variables][:inverter_cap_pv]
    ch = mod.ext[:variables][:ch]
    dis = mod.ext[:variables][:dis]
    e = mod.ext[:variables][:e]
    d_ELA = mod.ext[:variables][:d_ELA]
    d_VOLL = mod.ext[:variables][:d_VOLL]
    w_off_p = mod.ext[:variables][:w_off_p]
    w_inj_p = mod.ext[:variables][:w_inj_p]

    CfD_strike_price = mod.ext[:parameters][:CfD_strike_price]
    
    profit_EOM = mod.ext[:expressions][:profit] = @expression(mod, [jy = JY], sum(W[jd, jy] * (
                VOLL * (d_VOLL[jh, jd, jy] + d_ELA[jh, jd, jy])
                -(d_ELA[jh, jd, jy]^2 * VOLL) / (2 * (d_ELA_max[jh, jd, jy] ))
                + λ_EOM[jh, jd, jy] * g[jh, jd, jy]
            ) for jh in JH, jd in JD)
            
            - pv_cap * ICpv
            - storage_cap * ICs
            - inverter_cap_s * ICinvs
            - inverter_cap_pv * ICinvpv
    ) 
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    D_CfD = mod.ext[:variables][:D_CfD]
    profit_CfD = mod.ext[:expressions][:profitCfDutility] = @expression(mod, [jy = JY], sum(W[jd, jy] * ((CfD_strike_price[(c, g)] - λ_EOM[jh, jd, jy]) * D_CfD[(c, g)] * CfD_AF[(c, g)][jh, jd, jy]) for jh in JH, jd in JD, (c, g) in local_CfD_PAIRS))
    penalty_CfD = mod.ext[:expressions][:penalty_CfD] = @expression(mod, sum(ρ_CfD[(c, g)]/2 * (D_CfD[(c, g)] - g_bar_CfD[(c, g)])^2 for (c, g) in local_CfD_PAIRS))

    if is_risk
        α = mod.ext[:variables][:α]
        u = mod.ext[:variables][:u]
        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
            α - ((1/β) * sum(P[jy] * u[jy] for jy in JY)))
        
        mod.ext[:objective] = @objective(mod, Max,
            γ * sum(P[jy] * (profit_EOM[jy] + profit_CfD[jy]) for jy in JY)  + (1 - γ) * CVAR
            - penalty_EOM
            - penalty_CfD
        )
        if γ < 1
            for jy in JY
                delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
            end

            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
            α - (profit_EOM[jy] + profit_CfD[jy]) <= u[jy] )
        end

        else
            # Objective
            mod.ext[:objective] = @objective(mod, Max,
                sum(P[jy] * (profit_EOM[jy] + profit_CfD[jy]) for jy in JY)
                - penalty_EOM
                - penalty_CfD
            )
    end

    optimize!(mod)
    #=
    println("Termination status Consumer: ", termination_status(mod))
    println("Primal status: ", primal_status(mod))
    println("Dual status: ", dual_status(mod))
    =#
    return mod
end


function solve_consumer_agent_CfDPool!(mod::Model, consumer_id::String, is_risk::Bool)
    # Sets
    JH = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]
    JY = mod.ext[:sets][:JY]

    # Time series
    d_ELA_max = mod.ext[:timeseries][:d_ELA_max]
    d_VOLL_max = mod.ext[:timeseries][:d_VOLL_max]
    PV_AF = mod.ext[:timeseries][:PV_AF]
    AF_CfDPool = mod.ext[:timeseries][:AF_CfDPool]

    # Parameters
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    CfDPool_strike_price = mod.ext[:parameters][:CfDPool_strike_price]
    g_bar       = mod.ext[:parameters][:g_bar] 
    g_bar_CfDPool   = mod.ext[:parameters][:g_bar_CfDPool] 
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 
    ρ_CfDPool       = mod.ext[:parameters][:ρ_CfDPool] 
    ICpv = mod.ext[:parameters][:ICpv] 
    PV_cap_max = mod.ext[:parameters][:PV_cap_max] 
    ICs = mod.ext[:parameters][:ICs] 
    Storage_cap_max = mod.ext[:parameters][:Storage_cap_max] 
    ICinvs = mod.ext[:parameters][:ICinvs] 
    ICinvpv = mod.ext[:parameters][:ICinvpv] 
    EC = mod.ext[:parameters][:EC] 
    ED = mod.ext[:parameters][:ED]   
    Decay = mod.ext[:parameters][:Decay] 
    VOLL = mod.ext[:parameters][:VOLL]            
    wwith = mod.ext[:parameters][:wwith]                                   
    winj = mod.ext[:parameters][:winj]      
    γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
    β           = mod.ext[:parameters][:β] # risk aversion parametrization   
    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]                              

    # Variables
    g = mod.ext[:variables][:g]
    pv_cap = mod.ext[:variables][:pv_cap]
    gpv = mod.ext[:variables][:gpv]
    storage_cap = mod.ext[:variables][:storage_cap]
    inverter_cap_s = mod.ext[:variables][:inverter_cap_s]
    inverter_cap_pv = mod.ext[:variables][:inverter_cap_pv]
    ch = mod.ext[:variables][:ch]
    dis = mod.ext[:variables][:dis]
    e = mod.ext[:variables][:e]
    d_ELA = mod.ext[:variables][:d_ELA]
    d_VOLL = mod.ext[:variables][:d_VOLL]
    w_off_p = mod.ext[:variables][:w_off_p]
    w_inj_p = mod.ext[:variables][:w_inj_p]
    
    profit_EOM = mod.ext[:expressions][:profit] = @expression(mod, [jy = JY], sum(W[jd, jy] * (
                VOLL * (d_VOLL[jh, jd, jy] + d_ELA[jh, jd, jy])
                -(d_ELA[jh, jd, jy]^2 * VOLL) / (2 * (d_ELA_max[jh, jd, jy] ))
                + λ_EOM[jh, jd, jy] * g[jh, jd, jy]
            ) for jh in JH, jd in JD)
            
            - pv_cap * ICpv
            - storage_cap * ICs
            - inverter_cap_s * ICinvs
            - inverter_cap_pv * ICinvpv
    ) 
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    D_CfDPool = mod.ext[:variables][:D_CfDPool]
    profit_CfDPool = mod.ext[:expressions][:profitCfDPoolutility] = @expression(mod, [jy = JY], sum(W[jd, jy] * ((CfDPool_strike_price - λ_EOM[jh, jd, jy]) * D_CfDPool * AF_CfDPool[jh, jd, jy]) for jh in JH, jd in JD))
    af_pool_norm_sq = sum(AF_CfDPool[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY)
    af_pool_dot_gbar = sum(AF_CfDPool[jh, jd, jy] * g_bar_CfDPool[jh, jd, jy] for jh in JH, jd in JD, jy in JY)
    penalty_CfDPool = mod.ext[:expressions][:penalty_CfDPool] = @expression(mod, ρ_CfDPool/2 * (af_pool_norm_sq * D_CfDPool^2 - 2 * D_CfDPool * af_pool_dot_gbar))

    if is_risk
        α = mod.ext[:variables][:α]
        u = mod.ext[:variables][:u]
        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
            α - ((1/β) * sum(P[jy] * u[jy] for jy in JY)))
        
        mod.ext[:objective] = @objective(mod, Max,
            γ * sum(P[jy] * (profit_EOM[jy] + profit_CfDPool[jy]) for jy in JY)  + (1 - γ) * CVAR
            - penalty_EOM
            - penalty_CfDPool
        )
        if γ < 1
            for jy in JY
                delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
            end

            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
            α - (profit_EOM[jy] + profit_CfDPool[jy]) <= u[jy] )
        end

        else
            # Objective
            mod.ext[:objective] = @objective(mod, Max,
                sum(P[jy] * (profit_EOM[jy] + profit_CfDPool[jy]) for jy in JY)
                - penalty_EOM
                - penalty_CfDPool
            )
    end
    optimize!(mod)
    #=
    println("Termination status Consumer: ", termination_status(mod))
    println("Primal status: ", primal_status(mod))
    println("Dual status: ", dual_status(mod))
    =#
    return mod
end

function solve_consumer_agent_AO!(mod::Model, consumer_id::String, is_risk::Bool)
    set_optimizer_attribute(mod, "OutputFlag", 0)

    # Sets
    JH = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]
    JY = mod.ext[:sets][:JY]

    AO_PAIRS = mod.ext[:sets][:AO_PAIRS]
    local_AO_PAIRS = [(c, g) for (c, g) in AO_PAIRS if c == consumer_id]

    # Time series
    d_ELA_max = mod.ext[:timeseries][:d_ELA_max]
    d_VOLL_max = mod.ext[:timeseries][:d_VOLL_max]
    PV_AF = mod.ext[:timeseries][:PV_AF]

    # Parameters
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    λ_AO        = mod.ext[:parameters][:λ_AO] # strike price fixed exogenously
    λ_avg       = mod.ext[:parameters][:λ_EOM_scenario_average]
    g_bar       = mod.ext[:parameters][:g_bar] 
    g_bar_AO    = mod.ext[:parameters][:g_bar_AO] 
    premium_AO  = mod.ext[:parameters][:premium_AO] #this is adjusted every iteration
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 
    ρ_AO        = mod.ext[:parameters][:ρ_AO] 
    ICpv = mod.ext[:parameters][:ICpv] 
    PV_cap_max = mod.ext[:parameters][:PV_cap_max] 
    ICs = mod.ext[:parameters][:ICs] 
    Storage_cap_max = mod.ext[:parameters][:Storage_cap_max] 
    ICinvs = mod.ext[:parameters][:ICinvs] 
    ICinvpv = mod.ext[:parameters][:ICinvpv] 
    EC = mod.ext[:parameters][:EC] 
    ED = mod.ext[:parameters][:ED]   
    Decay = mod.ext[:parameters][:Decay] 
    VOLL = mod.ext[:parameters][:VOLL]            
    wwith = mod.ext[:parameters][:wwith]                                   
    winj = mod.ext[:parameters][:winj]      
    γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
    β           = mod.ext[:parameters][:β] # risk aversion parametrization   
    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]                              

    # Variables
    g = mod.ext[:variables][:g]
    pv_cap = mod.ext[:variables][:pv_cap]
    gpv = mod.ext[:variables][:gpv]
    storage_cap = mod.ext[:variables][:storage_cap]
    inverter_cap_s = mod.ext[:variables][:inverter_cap_s]
    inverter_cap_pv = mod.ext[:variables][:inverter_cap_pv]
    ch = mod.ext[:variables][:ch]
    dis = mod.ext[:variables][:dis]
    e = mod.ext[:variables][:e]
    d_ELA = mod.ext[:variables][:d_ELA]
    d_VOLL = mod.ext[:variables][:d_VOLL]
    w_off_p = mod.ext[:variables][:w_off_p]
    w_inj_p = mod.ext[:variables][:w_inj_p]

    
    profit_EOM = mod.ext[:expressions][:profit] = @expression(mod, [jy = JY], sum(W[jd, jy] * (
                VOLL * (d_VOLL[jh, jd, jy] + d_ELA[jh, jd, jy])
                -(d_ELA[jh, jd, jy]^2 * VOLL) / (2 * (d_ELA_max[jh, jd, jy] ))
                + λ_EOM[jh, jd, jy] * g[jh, jd, jy]
            ) for jh in JH, jd in JD)
            
            - pv_cap * ICpv
            - storage_cap * ICs
            - inverter_cap_s * ICinvs
            - inverter_cap_pv * ICinvpv
    ) 
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    D_AO      = mod.ext[:variables][:D_AO]
    # AO payoff (per unit): consumer receives max(λ_EOM - λ_AO, 0) when EOM price exceeds strike. Consumer D_AO ≤ 0, so option quantity Q = -D_AO ≥ 0.
    AO_payoff_jy = [sum(W[jd,jy] * max(λ_EOM[jh,jd,jy] - λ_AO, 0.0) for jh in JH, jd in JD) / sum(W[jd,jy] for jd in JD) for jy in JY] #divide by W because my W are not normalised to 1
    profit_AO = mod.ext[:expressions][:profitAOutility] = @expression(mod, [jy = JY], sum(AO_payoff_jy[jy] * -D_AO[(c,g)] + premium_AO[(c,g)] * D_AO[(c,g)]  for (c, g) in local_AO_PAIRS))
    # ADMM penalty: penalize deviation from consensus g_bar (same sign convention as D_AO).
    penalty_AO = mod.ext[:expressions][:penalty_AO] = @expression(mod, sum(ρ_AO[(c, g)]/2 * (D_AO[(c, g)] - g_bar_AO[(c, g)])^2 for (c, g) in local_AO_PAIRS))

 
    if is_risk
        α = mod.ext[:variables][:α]
        u = mod.ext[:variables][:u]
        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
            α - ((1/β) * sum(P[jy] * u[jy] for jy in JY)))
        
        mod.ext[:objective] = @objective(mod, Max,
                γ * sum(P[jy] * (profit_EOM[jy] + profit_AO[jy]) for jy in JY)  + (1 - γ) * CVAR
            - penalty_EOM
            - penalty_AO
        )
        if γ < 1
            for jy in JY
                delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
            end

            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
            α - (profit_EOM[jy] + profit_AO[jy]) <= u[jy] )
        end

    else
        # Objective
        mod.ext[:objective] = @objective(mod, Max,
            sum(P[jy] * (profit_EOM[jy] + profit_AO[jy]) for jy in JY)
            - penalty_EOM
            - penalty_AO
        )
    end
    
    optimize!(mod)
    #=
    println("Termination status Consumer: ", termination_status(mod))
    println("Primal status: ", primal_status(mod))
    println("Dual status: ", dual_status(mod))
    =#
    return mod
end

function solve_consumer_agent_AOPool!(mod::Model, consumer_id::String, is_risk::Bool)
    JH = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]
    JY = mod.ext[:sets][:JY]

    d_ELA_max = mod.ext[:timeseries][:d_ELA_max]
    d_VOLL_max = mod.ext[:timeseries][:d_VOLL_max]
    PV_AF = mod.ext[:timeseries][:PV_AF]

    λ_EOM       = mod.ext[:parameters][:λ_EOM]
    λ_AO        = mod.ext[:parameters][:λ_AO]
    AOPool_premium = mod.ext[:parameters][:AOPool_premium]
    g_bar       = mod.ext[:parameters][:g_bar]
    g_bar_AOPool   = mod.ext[:parameters][:g_bar_AOPool]
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM]
    ρ_AOPool       = mod.ext[:parameters][:ρ_AOPool]
    ICpv = mod.ext[:parameters][:ICpv]
    PV_cap_max = mod.ext[:parameters][:PV_cap_max]
    ICs = mod.ext[:parameters][:ICs]
    Storage_cap_max = mod.ext[:parameters][:Storage_cap_max]
    ICinvs = mod.ext[:parameters][:ICinvs]
    ICinvpv = mod.ext[:parameters][:ICinvpv]
    EC = mod.ext[:parameters][:EC]
    ED = mod.ext[:parameters][:ED]
    Decay = mod.ext[:parameters][:Decay]
    VOLL = mod.ext[:parameters][:VOLL]
    wwith = mod.ext[:parameters][:wwith]
    winj = mod.ext[:parameters][:winj]
    γ           = mod.ext[:parameters][:γ]
    β           = mod.ext[:parameters][:β]
    P           = mod.ext[:parameters][:P]
    W           = mod.ext[:parameters][:W]

    g = mod.ext[:variables][:g]
    pv_cap = mod.ext[:variables][:pv_cap]
    gpv = mod.ext[:variables][:gpv]
    storage_cap = mod.ext[:variables][:storage_cap]
    inverter_cap_s = mod.ext[:variables][:inverter_cap_s]
    inverter_cap_pv = mod.ext[:variables][:inverter_cap_pv]
    ch = mod.ext[:variables][:ch]
    dis = mod.ext[:variables][:dis]
    e = mod.ext[:variables][:e]
    d_ELA = mod.ext[:variables][:d_ELA]
    d_VOLL = mod.ext[:variables][:d_VOLL]
    w_off_p = mod.ext[:variables][:w_off_p]
    w_inj_p = mod.ext[:variables][:w_inj_p]

    profit_EOM = mod.ext[:expressions][:profit] = @expression(mod, [jy = JY], sum(W[jd, jy] * (
                VOLL * (d_VOLL[jh, jd, jy] + d_ELA[jh, jd, jy])
                -(d_ELA[jh, jd, jy]^2 * VOLL) / (2 * (d_ELA_max[jh, jd, jy]  ))
                + λ_EOM[jh, jd, jy] * g[jh, jd, jy]
            ) for jh in JH, jd in JD)
            - pv_cap * ICpv
            - storage_cap * ICs
            - inverter_cap_s * ICinvs
            - inverter_cap_pv * ICinvpv
    )
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    D_AOPool = mod.ext[:variables][:D_AOPool]
    AO_payoff_jy = [sum(W[jd,jy] * max(λ_EOM[jh,jd,jy] - λ_AO, 0.0) for jh in JH, jd in JD) / sum(W[jd,jy] for jd in JD) for jy in JY] #divide by W because my W are not normalised to 1
    profit_AOPool = mod.ext[:expressions][:profit_AOPool_utility] = @expression(mod, [jy = JY],
        AO_payoff_jy[jy] * (-D_AOPool)
        + AOPool_premium * D_AOPool
    )
    

    penalty_AOPool = mod.ext[:expressions][:penalty_AOPool] = @expression(mod, ρ_AOPool/2 * (D_AOPool - g_bar_AOPool)^2)

    if is_risk
        α = mod.ext[:variables][:α]
        u = mod.ext[:variables][:u]
        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
            α - ((1/β) * sum(P[jy] * u[jy] for jy in JY)))
        mod.ext[:objective] = @objective(mod, Max,
            γ * sum(P[jy] * (profit_EOM[jy] + profit_AOPool[jy]) for jy in JY)  + (1 - γ) * CVAR
            - penalty_EOM
            - penalty_AOPool
        )
        if γ < 1
            for jy in JY
                delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
            end
            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
            α - (profit_EOM[jy] + profit_AOPool[jy]) <= u[jy] )
        end
    else
        mod.ext[:objective] = @objective(mod, Max,
            sum(P[jy] * (profit_EOM[jy] + profit_AOPool[jy]) for jy in JY)
            - penalty_EOM
            - penalty_AOPool
        )
    end
    optimize!(mod)
    return mod
end


function solve_consumer_agent_CfD_AO!(mod::Model, consumer_id::String, is_risk::Bool)
    set_optimizer_attribute(mod, "OutputFlag", 0)

    # Sets
    JH = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]
    JY = mod.ext[:sets][:JY]
    CfD_PAIRS = mod.ext[:sets][:CfD_PAIRS]
    local_CfD_PAIRS = [(c, g) for (c, g) in CfD_PAIRS if c == consumer_id]
    AO_PAIRS = mod.ext[:sets][:AO_PAIRS]
    local_AO_PAIRS = [(c, g) for (c, g) in AO_PAIRS if c == consumer_id]

    # Time series
    d_ELA_max = mod.ext[:timeseries][:d_ELA_max]
    d_VOLL_max = mod.ext[:timeseries][:d_VOLL_max]
    PV_AF = mod.ext[:timeseries][:PV_AF]
    CfD_AF = mod.ext[:timeseries][:CfD_AF]

    # Parameters
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    λ_AO        = mod.ext[:parameters][:λ_AO] #fixed exogenously
    CfD_strike_price = mod.ext[:parameters][:CfD_strike_price]
    g_bar       = mod.ext[:parameters][:g_bar] 
    g_bar_CfD   = mod.ext[:parameters][:g_bar_CfD] 
    g_bar_AO    = mod.ext[:parameters][:g_bar_AO] 
    premium_AO  = mod.ext[:parameters][:premium_AO] #this is adjusted every iteration
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 
    ρ_CfD       = mod.ext[:parameters][:ρ_CfD] 
    ρ_AO        = mod.ext[:parameters][:ρ_AO] 
    ICpv = mod.ext[:parameters][:ICpv] 
    PV_cap_max = mod.ext[:parameters][:PV_cap_max] 
    ICs = mod.ext[:parameters][:ICs] 
    Storage_cap_max = mod.ext[:parameters][:Storage_cap_max] 
    ICinvs = mod.ext[:parameters][:ICinvs] 
    ICinvpv = mod.ext[:parameters][:ICinvpv] 
    EC = mod.ext[:parameters][:EC] 
    ED = mod.ext[:parameters][:ED]   
    Decay = mod.ext[:parameters][:Decay] 
    VOLL = mod.ext[:parameters][:VOLL]            
    wwith = mod.ext[:parameters][:wwith]                                   
    winj = mod.ext[:parameters][:winj]      
    γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
    β           = mod.ext[:parameters][:β] # risk aversion parametrization   
    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]                              

    # Variables
    g = mod.ext[:variables][:g]
    pv_cap = mod.ext[:variables][:pv_cap]
    gpv = mod.ext[:variables][:gpv]
    storage_cap = mod.ext[:variables][:storage_cap]
    inverter_cap_s = mod.ext[:variables][:inverter_cap_s]
    inverter_cap_pv = mod.ext[:variables][:inverter_cap_pv]
    ch = mod.ext[:variables][:ch]
    dis = mod.ext[:variables][:dis]
    e = mod.ext[:variables][:e]
    d_ELA = mod.ext[:variables][:d_ELA]
    d_VOLL = mod.ext[:variables][:d_VOLL]
    w_off_p = mod.ext[:variables][:w_off_p]
    w_inj_p = mod.ext[:variables][:w_inj_p]


    profit_EOM = mod.ext[:expressions][:profit] = @expression(mod, [jy = JY], sum(W[jd, jy] * (
                VOLL * (d_VOLL[jh, jd, jy] + d_ELA[jh, jd, jy])
                -(d_ELA[jh, jd, jy]^2 * VOLL) / (2 * (d_ELA_max[jh, jd, jy] ))
                + λ_EOM[jh, jd, jy] * g[jh, jd, jy]
            ) for jh in JH, jd in JD)
            
            - pv_cap * ICpv
            - storage_cap * ICs
            - inverter_cap_s * ICinvs
            - inverter_cap_pv * ICinvpv
    ) 
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    D_CfD = mod.ext[:variables][:D_CfD]
    profit_CfD = mod.ext[:expressions][:profitCfDutility] = @expression(mod, [jy = JY],
        sum(W[jd, jy] * ((CfD_strike_price[(c, g)] - λ_EOM[jh, jd, jy]) * D_CfD[(c, g)] * CfD_AF[(c, g)][jh, jd, jy])
            for jh in JH, jd in JD, (c, g) in local_CfD_PAIRS)
    )
    penalty_CfD = mod.ext[:expressions][:penalty_CfD] = @expression(mod,
        sum(ρ_CfD[(c, g)]/2 * (D_CfD[(c, g)] - g_bar_CfD[(c, g)])^2 for (c, g) in local_CfD_PAIRS)
    )

    D_AO = mod.ext[:variables][:D_AO]
    AO_payoff_jy = [sum(W[jd,jy] * max(λ_EOM[jh,jd,jy] - λ_AO, 0.0) for jh in JH, jd in JD) / sum(W[jd,jy] for jd in JD) for jy in JY]
    profit_AO = mod.ext[:expressions][:profitAOutility] = @expression(mod, [jy = JY],
        sum(AO_payoff_jy[jy] * -D_AO[(c,g)] + premium_AO[(c,g)] * D_AO[(c,g)] for (c, g) in local_AO_PAIRS)
    )
    penalty_AO = mod.ext[:expressions][:penalty_AO] = @expression(mod,
        sum(ρ_AO[(c, g)]/2 * (D_AO[(c, g)] - g_bar_AO[(c, g)])^2 for (c, g) in local_AO_PAIRS)
    )

    if is_risk
        α = mod.ext[:variables][:α]
        u = mod.ext[:variables][:u]
        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
            α - ((1/β) * sum(P[jy] * u[jy] for jy in JY)))

        mod.ext[:objective] = @objective(mod, Max,
            γ * sum(P[jy] * (profit_EOM[jy] + profit_CfD[jy] + profit_AO[jy]) for jy in JY) + (1 - γ) * CVAR
            - penalty_EOM
            - penalty_CfD
            - penalty_AO
        )
        if γ < 1
            for jy in JY
                delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
            end
            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                α - (profit_EOM[jy] + profit_CfD[jy] + profit_AO[jy]) <= u[jy] )
        end
    else
        mod.ext[:objective] = @objective(mod, Max,
            sum(P[jy] * (profit_EOM[jy] + profit_CfD[jy] + profit_AO[jy]) for jy in JY)
            - penalty_EOM
            - penalty_CfD
            - penalty_AO
        )
    end
    # Build feasibility relaxation as a new model

    optimize!(mod)
    #=
    println("Termination status Consumer: ", termination_status(mod))
    println("Primal status: ", primal_status(mod))
    println("Dual status: ", dual_status(mod))
    =#
    return mod
end

function solve_consumer_agent_CfD_AOPool!(mod::Model, consumer_id::String, is_risk::Bool)
    set_optimizer_attribute(mod, "OutputFlag", 0)
    JH = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]
    JY = mod.ext[:sets][:JY]
    CfD_PAIRS = mod.ext[:sets][:CfD_PAIRS]
    local_CfD_PAIRS = [(c, g) for (c, g) in CfD_PAIRS if c == consumer_id]

    d_ELA_max = mod.ext[:timeseries][:d_ELA_max]
    d_VOLL_max = mod.ext[:timeseries][:d_VOLL_max]
    CfD_AF = mod.ext[:timeseries][:CfD_AF]
    λ_EOM = mod.ext[:parameters][:λ_EOM]
    λ_AO = mod.ext[:parameters][:λ_AO]
    g_bar = mod.ext[:parameters][:g_bar]
    g_bar_CfD = mod.ext[:parameters][:g_bar_CfD]
    g_bar_AOPool = mod.ext[:parameters][:g_bar_AOPool]
    ρ_EOM = mod.ext[:parameters][:ρ_EOM]
    ρ_CfD = mod.ext[:parameters][:ρ_CfD]
    ρ_AOPool = mod.ext[:parameters][:ρ_AOPool]
    AOPool_premium = mod.ext[:parameters][:AOPool_premium]
    CfD_strike_price = mod.ext[:parameters][:CfD_strike_price]
    ICpv = mod.ext[:parameters][:ICpv]
    PV_cap_max = mod.ext[:parameters][:PV_cap_max]
    ICs = mod.ext[:parameters][:ICs]
    Storage_cap_max = mod.ext[:parameters][:Storage_cap_max]
    ICinvs = mod.ext[:parameters][:ICinvs]
    ICinvpv = mod.ext[:parameters][:ICinvpv]
    EC = mod.ext[:parameters][:EC]
    ED = mod.ext[:parameters][:ED]
    Decay = mod.ext[:parameters][:Decay]
    VOLL = mod.ext[:parameters][:VOLL]
    wwith = mod.ext[:parameters][:wwith]
    winj = mod.ext[:parameters][:winj]
    γ = mod.ext[:parameters][:γ]
    β = mod.ext[:parameters][:β]
    P = mod.ext[:parameters][:P]
    W = mod.ext[:parameters][:W]

    g = mod.ext[:variables][:g]
    pv_cap = mod.ext[:variables][:pv_cap]
    gpv = mod.ext[:variables][:gpv]
    storage_cap = mod.ext[:variables][:storage_cap]
    inverter_cap_s = mod.ext[:variables][:inverter_cap_s]
    inverter_cap_pv = mod.ext[:variables][:inverter_cap_pv]
    ch = mod.ext[:variables][:ch]
    dis = mod.ext[:variables][:dis]
    e = mod.ext[:variables][:e]
    d_ELA = mod.ext[:variables][:d_ELA]
    d_VOLL = mod.ext[:variables][:d_VOLL]
    w_off_p = mod.ext[:variables][:w_off_p]
    w_inj_p = mod.ext[:variables][:w_inj_p]

    profit_EOM = mod.ext[:expressions][:profit] = @expression(mod, [jy = JY], sum(W[jd, jy] * (
                VOLL * (d_VOLL[jh, jd, jy] + d_ELA[jh, jd, jy])
                -(d_ELA[jh, jd, jy]^2 * VOLL) / (2 * (d_ELA_max[jh, jd, jy]))
                + λ_EOM[jh, jd, jy] * g[jh, jd, jy]
            ) for jh in JH, jd in JD)
            - pv_cap * ICpv
            - storage_cap * ICs
            - inverter_cap_s * ICinvs
            - inverter_cap_pv * ICinvpv
    )
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY)))

    D_CfD = mod.ext[:variables][:D_CfD]
    profit_CfD = mod.ext[:expressions][:profitCfDutility] = @expression(mod, [jy = JY], sum(W[jd, jy] * ((CfD_strike_price[(c, g)] - λ_EOM[jh, jd, jy]) * D_CfD[(c, g)] * CfD_AF[(c, g)][jh, jd, jy]) for jh in JH, jd in JD, (c, g) in local_CfD_PAIRS))
    penalty_CfD = mod.ext[:expressions][:penalty_CfD] = @expression(mod, sum(ρ_CfD[(c, g)]/2 * (D_CfD[(c, g)] - g_bar_CfD[(c, g)])^2 for (c, g) in local_CfD_PAIRS))

    D_AOPool = mod.ext[:variables][:D_AOPool]
    profit_AOPool = mod.ext[:expressions][:profit_AOPool_utility] = @expression(mod, [jy = JY],
        sum(W[jd, jy] * max(λ_EOM[jh, jd, jy] - λ_AO, 0.0) for jh in JH, jd in JD) * (-D_AOPool)
        + AOPool_premium * D_AOPool
    )
    penalty_AOPool = mod.ext[:expressions][:penalty_AOPool] = @expression(mod, ρ_AOPool/2 * (D_AOPool - g_bar_AOPool)^2)

    if is_risk
        α = mod.ext[:variables][:α]
        u = mod.ext[:variables][:u]
        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
            α - ((1/β) * sum(P[jy] * u[jy] for jy in JY)))
        mod.ext[:objective] = @objective(mod, Max,
            γ * sum(P[jy] * (profit_EOM[jy] + profit_CfD[jy] + profit_AOPool[jy]) for jy in JY) + (1 - γ) * CVAR
            - penalty_EOM
            - penalty_CfD
            - penalty_AOPool
        )
        if γ < 1
            for jy in JY
                delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
            end
            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                α - (profit_EOM[jy] + profit_CfD[jy] + profit_AOPool[jy]) <= u[jy])
        end
    else
        mod.ext[:objective] = @objective(mod, Max,
            sum(P[jy] * (profit_EOM[jy] + profit_CfD[jy] + profit_AOPool[jy]) for jy in JY)
            - penalty_EOM
            - penalty_CfD
            - penalty_AOPool
        )
    end
    optimize!(mod)
    return mod
end

function solve_consumer_agent_CfDPool_AO!(mod::Model, consumer_id::String, is_risk::Bool)
    set_optimizer_attribute(mod, "OutputFlag", 0)
    JH = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]
    JY = mod.ext[:sets][:JY]
    AO_PAIRS = mod.ext[:sets][:AO_PAIRS]
    local_AO_PAIRS = [(c, g) for (c, g) in AO_PAIRS if c == consumer_id]

    d_ELA_max = mod.ext[:timeseries][:d_ELA_max]
    d_VOLL_max = mod.ext[:timeseries][:d_VOLL_max]
    PV_AF = mod.ext[:timeseries][:PV_AF]
    AF_CfDPool = mod.ext[:timeseries][:AF_CfDPool]

    λ_EOM = mod.ext[:parameters][:λ_EOM]
    λ_AO = mod.ext[:parameters][:λ_AO]
    CfDPool_strike_price = mod.ext[:parameters][:CfDPool_strike_price]
    g_bar = mod.ext[:parameters][:g_bar]
    g_bar_CfDPool = mod.ext[:parameters][:g_bar_CfDPool]
    g_bar_AO = mod.ext[:parameters][:g_bar_AO]
    premium_AO = mod.ext[:parameters][:premium_AO]
    ρ_EOM = mod.ext[:parameters][:ρ_EOM]
    ρ_CfDPool = mod.ext[:parameters][:ρ_CfDPool]
    ρ_AO = mod.ext[:parameters][:ρ_AO]
    ICpv = mod.ext[:parameters][:ICpv]
    PV_cap_max = mod.ext[:parameters][:PV_cap_max]
    ICs = mod.ext[:parameters][:ICs]
    Storage_cap_max = mod.ext[:parameters][:Storage_cap_max]
    ICinvs = mod.ext[:parameters][:ICinvs]
    ICinvpv = mod.ext[:parameters][:ICinvpv]
    EC = mod.ext[:parameters][:EC]
    ED = mod.ext[:parameters][:ED]
    Decay = mod.ext[:parameters][:Decay]
    VOLL = mod.ext[:parameters][:VOLL]
    wwith = mod.ext[:parameters][:wwith]
    winj = mod.ext[:parameters][:winj]
    γ = mod.ext[:parameters][:γ]
    β = mod.ext[:parameters][:β]
    P = mod.ext[:parameters][:P]
    W = mod.ext[:parameters][:W]

    g = mod.ext[:variables][:g]
    pv_cap = mod.ext[:variables][:pv_cap]
    gpv = mod.ext[:variables][:gpv]
    storage_cap = mod.ext[:variables][:storage_cap]
    inverter_cap_s = mod.ext[:variables][:inverter_cap_s]
    inverter_cap_pv = mod.ext[:variables][:inverter_cap_pv]
    ch = mod.ext[:variables][:ch]
    dis = mod.ext[:variables][:dis]
    e = mod.ext[:variables][:e]
    d_ELA = mod.ext[:variables][:d_ELA]
    d_VOLL = mod.ext[:variables][:d_VOLL]
    w_off_p = mod.ext[:variables][:w_off_p]
    w_inj_p = mod.ext[:variables][:w_inj_p]

    profit_EOM = mod.ext[:expressions][:profit] = @expression(mod, [jy = JY], sum(W[jd, jy] * (
                VOLL * (d_VOLL[jh, jd, jy] + d_ELA[jh, jd, jy])
                -(d_ELA[jh, jd, jy]^2 * VOLL) / (2 * (d_ELA_max[jh, jd, jy]))
                + λ_EOM[jh, jd, jy] * g[jh, jd, jy]
            ) for jh in JH, jd in JD)
            - pv_cap * ICpv
            - storage_cap * ICs
            - inverter_cap_s * ICinvs
            - inverter_cap_pv * ICinvpv
    )
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY)))

    D_CfDPool = mod.ext[:variables][:D_CfDPool]
    profit_CfDPool = mod.ext[:expressions][:profitCfDPoolutility] = @expression(mod, [jy = JY], sum(W[jd, jy] * ((CfDPool_strike_price - λ_EOM[jh, jd, jy]) * D_CfDPool * AF_CfDPool[jh, jd, jy]) for jh in JH, jd in JD))
    af_pool_norm_sq = sum(AF_CfDPool[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY)
    af_pool_dot_gbar = sum(AF_CfDPool[jh, jd, jy] * g_bar_CfDPool[jh, jd, jy] for jh in JH, jd in JD, jy in JY)
    penalty_CfDPool = mod.ext[:expressions][:penalty_CfDPool] = @expression(mod, ρ_CfDPool/2 * (af_pool_norm_sq * D_CfDPool^2 - 2 * D_CfDPool * af_pool_dot_gbar))

    D_AO = mod.ext[:variables][:D_AO]
    AO_payoff_jy = [sum(W[jd,jy] * max(λ_EOM[jh,jd,jy] - λ_AO, 0.0) for jh in JH, jd in JD) / sum(W[jd,jy] for jd in JD) for jy in JY]
    profit_AO = mod.ext[:expressions][:profitAOutility] = @expression(mod, [jy = JY], sum(AO_payoff_jy[jy] * -D_AO[(c,g)] + premium_AO[(c,g)] * D_AO[(c,g)] for (c, g) in local_AO_PAIRS))
    penalty_AO = mod.ext[:expressions][:penalty_AO] = @expression(mod, sum(ρ_AO[(c, g)]/2 * (D_AO[(c, g)] - g_bar_AO[(c, g)])^2 for (c, g) in local_AO_PAIRS))

    if is_risk
        α = mod.ext[:variables][:α]
        u = mod.ext[:variables][:u]
        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
            α - ((1/β) * sum(P[jy] * u[jy] for jy in JY)))
        mod.ext[:objective] = @objective(mod, Max,
            γ * sum(P[jy] * (profit_EOM[jy] + profit_CfDPool[jy] + profit_AO[jy]) for jy in JY) + (1 - γ) * CVAR
            - penalty_EOM
            - penalty_CfDPool
            - penalty_AO
        )
        if γ < 1
            for jy in JY
                delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
            end
            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                α - (profit_EOM[jy] + profit_CfDPool[jy] + profit_AO[jy]) <= u[jy])
        end
    else
        mod.ext[:objective] = @objective(mod, Max,
            sum(P[jy] * (profit_EOM[jy] + profit_CfDPool[jy] + profit_AO[jy]) for jy in JY)
            - penalty_EOM
            - penalty_CfDPool
            - penalty_AO
        )
    end
    optimize!(mod)
    return mod
end


function solve_consumer_agent_CfDPool_AOPool!(mod::Model, consumer_id::String, is_risk::Bool)
    set_optimizer_attribute(mod, "OutputFlag", 0)
    JH = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]
    JY = mod.ext[:sets][:JY]

    d_ELA_max = mod.ext[:timeseries][:d_ELA_max]
    d_VOLL_max = mod.ext[:timeseries][:d_VOLL_max]
    AF_CfDPool = mod.ext[:timeseries][:AF_CfDPool]
    λ_EOM = mod.ext[:parameters][:λ_EOM]
    λ_AO = mod.ext[:parameters][:λ_AO]
    CfDPool_strike_price = mod.ext[:parameters][:CfDPool_strike_price]
    g_bar = mod.ext[:parameters][:g_bar]
    g_bar_CfDPool = mod.ext[:parameters][:g_bar_CfDPool]
    g_bar_AOPool = mod.ext[:parameters][:g_bar_AOPool]
    ρ_EOM = mod.ext[:parameters][:ρ_EOM]
    ρ_CfDPool = mod.ext[:parameters][:ρ_CfDPool]
    ρ_AOPool = mod.ext[:parameters][:ρ_AOPool]
    AOPool_premium = mod.ext[:parameters][:AOPool_premium]
    ICpv = mod.ext[:parameters][:ICpv]
    PV_cap_max = mod.ext[:parameters][:PV_cap_max]
    ICs = mod.ext[:parameters][:ICs]
    Storage_cap_max = mod.ext[:parameters][:Storage_cap_max]
    ICinvs = mod.ext[:parameters][:ICinvs]
    ICinvpv = mod.ext[:parameters][:ICinvpv]
    EC = mod.ext[:parameters][:EC]
    ED = mod.ext[:parameters][:ED]
    Decay = mod.ext[:parameters][:Decay]
    VOLL = mod.ext[:parameters][:VOLL]
    wwith = mod.ext[:parameters][:wwith]
    winj = mod.ext[:parameters][:winj]
    γ = mod.ext[:parameters][:γ]
    β = mod.ext[:parameters][:β]
    P = mod.ext[:parameters][:P]
    W = mod.ext[:parameters][:W]

    g = mod.ext[:variables][:g]
    pv_cap = mod.ext[:variables][:pv_cap]
    gpv = mod.ext[:variables][:gpv]
    storage_cap = mod.ext[:variables][:storage_cap]
    inverter_cap_s = mod.ext[:variables][:inverter_cap_s]
    inverter_cap_pv = mod.ext[:variables][:inverter_cap_pv]
    ch = mod.ext[:variables][:ch]
    dis = mod.ext[:variables][:dis]
    e = mod.ext[:variables][:e]
    d_ELA = mod.ext[:variables][:d_ELA]
    d_VOLL = mod.ext[:variables][:d_VOLL]
    w_off_p = mod.ext[:variables][:w_off_p]
    w_inj_p = mod.ext[:variables][:w_inj_p]

    profit_EOM = mod.ext[:expressions][:profit] = @expression(mod, [jy = JY], sum(W[jd, jy] * (
                VOLL * (d_VOLL[jh, jd, jy] + d_ELA[jh, jd, jy])
                -(d_ELA[jh, jd, jy]^2 * VOLL) / (2 * (d_ELA_max[jh, jd, jy]))
                + λ_EOM[jh, jd, jy] * g[jh, jd, jy]
            ) for jh in JH, jd in JD)
            - pv_cap * ICpv
            - storage_cap * ICs
            - inverter_cap_s * ICinvs
            - inverter_cap_pv * ICinvpv
    )
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY)))

    D_CfDPool = mod.ext[:variables][:D_CfDPool]
    profit_CfDPool = mod.ext[:expressions][:profitCfDPoolutility] = @expression(mod, [jy = JY], sum(W[jd, jy] * ((CfDPool_strike_price - λ_EOM[jh, jd, jy]) * D_CfDPool * AF_CfDPool[jh, jd, jy]) for jh in JH, jd in JD))
    af_pool_norm_sq = sum(AF_CfDPool[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY)
    af_pool_dot_gbar = sum(AF_CfDPool[jh, jd, jy] * g_bar_CfDPool[jh, jd, jy] for jh in JH, jd in JD, jy in JY)
    penalty_CfDPool = mod.ext[:expressions][:penalty_CfDPool] = @expression(mod, ρ_CfDPool/2 * (af_pool_norm_sq * D_CfDPool^2 - 2 * D_CfDPool * af_pool_dot_gbar))

    D_AOPool = mod.ext[:variables][:D_AOPool]
    profit_AOPool = mod.ext[:expressions][:profit_AOPool_utility] = @expression(mod, [jy = JY],
        sum(W[jd, jy] * max(λ_EOM[jh, jd, jy] - λ_AO, 0.0) for jh in JH, jd in JD) * (-D_AOPool)
        + AOPool_premium * D_AOPool
    )
    penalty_AOPool = mod.ext[:expressions][:penalty_AOPool] = @expression(mod, ρ_AOPool/2 * (D_AOPool - g_bar_AOPool)^2)

    if is_risk
        α = mod.ext[:variables][:α]
        u = mod.ext[:variables][:u]
        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
            α - ((1/β) * sum(P[jy] * u[jy] for jy in JY)))
        mod.ext[:objective] = @objective(mod, Max,
            γ * sum(P[jy] * (profit_EOM[jy] + profit_CfDPool[jy] + profit_AOPool[jy]) for jy in JY) + (1 - γ) * CVAR
            - penalty_EOM
            - penalty_CfDPool
            - penalty_AOPool
        )
        if γ < 1
            for jy in JY
                delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
            end
            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                α - (profit_EOM[jy] + profit_CfDPool[jy] + profit_AOPool[jy]) <= u[jy])
        end
    else
        mod.ext[:objective] = @objective(mod, Max,
            sum(P[jy] * (profit_EOM[jy] + profit_CfDPool[jy] + profit_AOPool[jy]) for jy in JY)
            - penalty_EOM
            - penalty_CfDPool
            - penalty_AOPool
        )
    end
    optimize!(mod)
    return mod
end
