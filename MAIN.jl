# =============================================================================
# MAIN.jl — ADMM electricity market with EOM, optional CfD/Pool, and options (AO)
# =============================================================================
# Topic: ADMM electricity market with EOM, optional CfD/Pool, and options (AO)
# Author: Milena Tings
# Last update: March 2026
#
# Run modes: adjust `beta_values` and `market_setups` below (one run per setup × β).
# =============================================================================

# Include packages 
using JuMP, Gurobi # Optimization packages
using DataFrames, CSV, YAML, DataStructures # dataprocessing
using ProgressBars, Printf # progress bar
using TimerOutputs # profiling 
using Base.Threads: @spawn 
using Base: split
using ArgParse # Parsing arguments from the command line
using Statistics
using Dates
# using JLD2 # save workspace

# Project root (directory containing MAIN.jl); used for Input/, Results/, Source/
home_dir = @__DIR__

# Gurobi environment to suppress output
println("Define Gurobi environment...")
println("        ")
const GUROBI_ENV = Gurobi.Env()
GRBsetparam(GUROBI_ENV, "OutputFlag", "0")
GRBsetparam(GUROBI_ENV, "Threads", "8")
println("        ")

# Include functions
include(joinpath(home_dir,"Source","define_common_parameters.jl"))
include(joinpath(home_dir,"Source","define_EOM_parameters.jl"))
include(joinpath(home_dir,"Source","define_consumer_parameters.jl"))
include(joinpath(home_dir,"Source","define_generator_parameters.jl"))
include(joinpath(home_dir,"Source","build_consumer_agent.jl"))
include(joinpath(home_dir,"Source","build_generator_agent.jl"))
include(joinpath(home_dir,"Source","define_results.jl"))
include(joinpath(home_dir,"Source","ADMM.jl"))
include(joinpath(home_dir,"Source","ADMM_subroutine.jl"))
include(joinpath(home_dir,"Source","solve_consumer_agent.jl"))
include(joinpath(home_dir,"Source","solve_generator_agent.jl"))
include(joinpath(home_dir,"Source","update_rho.jl"))
include(joinpath(home_dir,"Source","save_results.jl"))
include(joinpath(home_dir,"Source","auxiliary_funcions.jl"))



# ---------------------------------------------------------------------------
# 1. Configuration: data source, scenario count, run mode
# ---------------------------------------------------------------------------
# Quick sanity test (small): 3-consumer config, 2 scenarios, 1 representative day, beta=1.0.
SMALL_TEST_CASE = true
SMALL_TEST_N_SCENARIOS = 3
SMALL_TEST_N_REPR_DAYS = 1
SMALL_TEST_N_CONSUMERS = 2

function _apply_small_test_overrides!(cfg::Dict, n_repr_days::Int, n_timesteps::Int, n_consumers::Int)
    cfg["General"]["nReprDays"] = n_repr_days
    cfg["General"]["nTimesteps"] = n_timesteps
    if haskey(cfg, "Consumers")
        consumer_keys = sort(collect(keys(cfg["Consumers"])))
        keep_keys = Set(consumer_keys[1:min(n_consumers, length(consumer_keys))])
        for k in collect(keys(cfg["Consumers"]))
            if !(k in keep_keys)
                delete!(cfg["Consumers"], k)
            end
        end
    end
    return cfg
end

# Clustered representative days: Input/clusteredrepresentativedays (decision_variables_short, resulting_profiles)
USE_CLUSTERED_REPR_DAYS = true
# Run 9 or 27 scenarios: false = 9 (one per time series), true = 27 (9 × 3 fuel). Built in section 2 below.
CROSS_TIMESERIES_WITH_FUEL = false
# AO strike (million €/GWh) comes from config (General.λ_AO).
# Data common to all scenarios data
if USE_CLUSTERED_REPR_DAYS
    CONFIG_FILE = "config_10consumers.yaml"
    data = YAML.load_file(joinpath(home_dir, "Input", CONFIG_FILE))
else
    CONFIG_FILE = "config.yaml"
    data = YAML.load_file(joinpath(home_dir, "Input", CONFIG_FILE))
end

# ---------------------------------------------------------------------------
# 2. Load time series and representative days (and build scenario set)
# ---------------------------------------------------------------------------
ts = Dict()
order_matrix = Dict()
repr_days = Dict()

if USE_CLUSTERED_REPR_DAYS
    # Load from Input/clusteredrepresentativedays: one subfolder per time-series (e.g. 2020_S1, 2021_S2, ...)
    clustered_dir = joinpath(home_dir, "Input", "clusteredrepresentativedays")
    scenario_folders = sort([d for d in readdir(clustered_dir) if isdir(joinpath(clustered_dir, d))])
    if SMALL_TEST_CASE
        scenario_folders = scenario_folders[1:min(SMALL_TEST_N_SCENARIOS, length(scenario_folders))]
    end
    n_timeseries = length(scenario_folders)   # 9 folders => 9 time series (ts[1]..ts[9])
    fuel_scenarios_list = ["Low", "Mid", "High"]
    n_timesteps = 24
    for (scen_idx, folder) in enumerate(scenario_folders)
        subdir = joinpath(clustered_dir, folder)
        # Representative days: decision_variables_short (periods, weights)
        repr_df = CSV.read(joinpath(subdir, "decision_variables_short.csv"), DataFrame)
        if SMALL_TEST_CASE
            repr_df = repr_df[1:min(SMALL_TEST_N_REPR_DAYS, nrow(repr_df)), :]
        end
        n_repr_days = nrow(repr_df)
        repr_days[scen_idx] = repr_df
        # Timeseries: resulting_profiles (period, time_step, Load, Wind_Onshore, ...)
        profiles = CSV.read(joinpath(subdir, "resulting_profiles.csv"), DataFrame)
        # Build ts[scen_idx] with n_repr_days * 24 rows so row = (jd-1)*24 + jh matches downstream indexing
        orig_periods = repr_df[!, :periods]
        row_indices = Int[]
        for jd in 1:n_repr_days
            period = orig_periods[jd]
            for jh in 1:n_timesteps
                idx = findfirst(r -> r.period == period && r.time_step == jh, eachrow(profiles))
                push!(row_indices, idx)
            end
        end
        ts_df = profiles[row_indices, :]
        # Rename to match config (LOAD, WIND_ONSHORE, SOLAR_*). Keep Cons_1..Cons_10 for 10-consumer config.
        col_rename = Dict(
            :Load => :LOAD, :Wind_Onshore => :WIND_ONSHORE, :Wind_Offshore => :WIND_OFFSHORE,
            :Solar_South => :SOLAR_SOUTH, :Solar_East_West => :SOLAR_WEST, :Solar_Commercial => :SOLAR_COMMERCIAL
        )
        for (on, nn) in col_rename
            if on in names(ts_df)
                rename!(ts_df, on => nn)
            end
        end
        ts[scen_idx] = ts_df
        # So downstream row = (period-1)*24 + jh works, set periods to 1,2,...,n_repr_days
        repr_days[scen_idx][!, :periods] = collect(1:n_repr_days)
    end
    data["General"]["nReprDays"] = nrow(repr_days[1])
    data["General"]["nTimesteps"] = n_timesteps

    # Build scenario set: either 9 (one per folder, fuel from S1/S2/S3) or 27 (9 time series × 3 fuel)
    fuel_map = Dict("S1" => "Low", "S2" => "Mid", "S3" => "High")
    if CROSS_TIMESERIES_WITH_FUEL
        n_scenarios = n_timeseries * length(fuel_scenarios_list)   # 27
        scenarios = Dict{Int, Dict{Symbol, Any}}()
        for jy in 1:n_scenarios
            ts_idx = div(jy - 1, length(fuel_scenarios_list)) + 1   # 1..9
            fuel_idx = mod1(jy, length(fuel_scenarios_list))       # 1,2,3
            fuel_name = fuel_scenarios_list[fuel_idx]
            folder_name = scenario_folders[ts_idx]
            scenarios[jy] = Dict(
                :year => ts_idx,
                :scenario_name => folder_name * "_" * fuel_name,
                :year_name => split(folder_name, "_")[1],
                :fuel_scenario => fuel_name,
            )
        end
        println("Clustered representative days: ", n_timeseries, " time series × ", length(fuel_scenarios_list), " fuel = ", n_scenarios, " scenarios, ", data["General"]["nReprDays"], " repr days each.")
    else
        n_scenarios = n_timeseries
        scenarios = Dict(scen_idx => Dict(
            :year => scen_idx,
            :scenario_name => scenario_folders[scen_idx],
            :year_name => split(scenario_folders[scen_idx], "_")[1],
            :fuel_scenario => get(fuel_map, split(scenario_folders[scen_idx], "_")[2], split(scenario_folders[scen_idx], "_")[2])
        ) for scen_idx in 1:n_timeseries)
        println("Clustered representative days: ", n_scenarios, " scenarios (fuel from folder S1/S2/S3), ", data["General"]["nReprDays"], " repr days each.")
    end
    years = Dict(scen_idx => scenario_folders[scen_idx] for scen_idx in 1:n_timeseries)
else
    # Original: years × fuel scenarios, timeseries and weights per year
    years = Dict(1 => "2days_high", 2 => "2days_low", 3 => "2days_mid")
    fuel_scenarios = ["Low", "Mid", "High"]
    scenarios = Dict()
    scenario_counter = 1
    for (yr_key, yr_name) in years
        for fuel_scenario in fuel_scenarios
            scenarios[scenario_counter] = Dict(
                :year => yr_key,
                :year_name => yr_name,
                :fuel_scenario => fuel_scenario,
                :scenario_name => "$(yr_name)_$(fuel_scenario)"
            )
            global scenario_counter += 1
        end
    end
    for yr in keys(years)
        ts[yr] = CSV.read(joinpath(home_dir, "Input", string("timeseries_", years[yr], ".csv")), delim=";", DataFrame)
        repr_days[yr] = CSV.read(joinpath(home_dir, "Input", string("representative_days_weights_", years[yr], ".csv")), delim=";", DataFrame)
    end
end

# Load fuel prices
fuel_prices = CSV.read(joinpath(home_dir, "Input", "fuelprices.csv"), DataFrame, delim=";")

# Create folder for results
if isdir(joinpath(home_dir,string("Results"))) != 1
    mkdir(joinpath(home_dir,string("Results")))
end


println("    ")
println("Including all required input data: done")
println("   ")

# ---------------------------------------------------------------------------
# 4. Runs: edit `beta_values` and `market_setups` to debug (each setup × each β).
#    Tuple: (folder_name, CfD_market_active, CfDPool_market_active, AOPool_market_active, AO_bilateral).
# ---------------------------------------------------------------------------
beta_values = SMALL_TEST_CASE ? [1.0, 0.8, 0.6, 0.4, 0.2] : [1.0, 0.8, 0.6, 0.4, 0.2]
market_setups = [
    ("EOM_only", false, false, false, false),
    #("AO", false, false, false, true),
    #("CfD", true, false, false, false),
    #("AOPool", false, false, true, false),
    #("CfDPool", false, true, false, false),
    #("CfD_AO", true, false, false, true),
    #("CfDPool_AO", false, true, false, true),
    #("CfD_AOPool", true, false, true, false),
    #("CfDPool_AOPool", false, true, true, false),
]

scenario_label = CROSS_TIMESERIES_WITH_FUEL ? "27scen" : "9scen"

for setup in market_setups
    setup_name, cf, pool, ao_pool, ao = setup
    data_cfg = YAML.load_file(joinpath(home_dir, "Input", CONFIG_FILE))
    if SMALL_TEST_CASE
        _apply_small_test_overrides!(data_cfg, nrow(repr_days[1]), n_timesteps, SMALL_TEST_N_CONSUMERS)
    end
    strike_for_ao = (ao || ao_pool) ? data_cfg["General"]["λ_AO"] : nothing
    setup_folder = ao ? "AO_strike_$(replace(string(strike_for_ao), '.' => '_'))" : (ao_pool ? "AOPool" : setup_name)
    results_subdir_base = "$(scenario_label)/$(setup_folder)"
    println("")
    println("========== $scenario_label / $setup_folder ($setup_name) ==========")
    for beta_val in beta_values
        println("  --- beta = $beta_val ---")
        run_data = YAML.load_file(joinpath(home_dir, "Input", CONFIG_FILE))
        if SMALL_TEST_CASE
            _apply_small_test_overrides!(run_data, nrow(repr_days[1]), n_timesteps, SMALL_TEST_N_CONSUMERS)
        end
        run_data["General"]["CfD_market_active"] = cf ? "YES" : "NO"
        run_data["General"]["CfDPool_market_active"] = pool ? "YES" : "NO"
        run_data["General"]["AOPool_market_active"] = ao_pool ? "YES" : "NO"
        run_data["General"]["AO_market_active"] = ao ? "YES" : "NO"
        run_data["General"]["beta"] = beta_val
        run_data["General"]["risk"] = "YES"
        if strike_for_ao !== nothing
            run_data["General"]["λ_AO"] = strike_for_ao
        end
        for c in keys(run_data["Consumers"])
            run_data["Consumers"][c]["beta"] = beta_val
        end
        for g in keys(run_data["Generators"])
            run_data["Generators"][g]["beta"] = beta_val
        end
        sens_str = "beta$(replace(string(beta_val), '.' => '_'))"
        is_risk = uppercase(run_data["General"]["risk"]) == "YES"
        CfD_market_active = run_data["General"]["CfD_market_active"] == "YES"
        CfDPool_market_active = run_data["General"]["CfDPool_market_active"] == "YES"
        AOPool_market_active = run_data["General"]["AOPool_market_active"] == "YES"
        AO_market_active = run_data["General"]["AO_market_active"] == "YES"
        agents = Dict()
        agents[:Gen] = [id for id in keys(run_data["Generators"])]
        agents[:Cons] = [id for id in keys(run_data["Consumers"])]
        agents[:all] = union(agents[:Gen], agents[:Cons])
        agents[:eom] = union(agents[:Gen], agents[:Cons])
        agents[:GensCfD] = []
        agents[:GensAO] = []
        agents[:CfD] = []
        agents[:AO] = []
        if CfD_market_active || CfDPool_market_active
            agents[:GensCfD] = [id for id in keys(run_data["Generators"]) if run_data["Generators"][id]["CfD"] == "YES"]
            agents[:CfD] = union(agents[:Cons], agents[:GensCfD])
        end
        if AO_market_active || AOPool_market_active
            agents[:GensAO] = [id for id in keys(run_data["Generators"]) if run_data["Generators"][id]["AO"] == "YES"]
            agents[:AO] = union(agents[:Cons], agents[:GensAO])
        end
        if AOPool_market_active
            agents[:AOPool] = union(agents[:Cons], agents[:GensAO])
        end
        mdict = Dict(i => Model(optimizer_with_attributes(() -> Gurobi.Optimizer(GUROBI_ENV))) for i in agents[:all])
        EOM = Dict()
        CfD = Dict()
        AO = Dict()
        CfD["global_AF_dict"] = Dict{String, Array{Float64,3}}()
        define_EOM_parameters!(EOM, run_data, ts, repr_days, scenarios)
        W_matrix = zeros(run_data["General"]["nReprDays"], length(scenarios))
        for (scen_idx, scen) in scenarios
            yr = scen[:year]
            available_weights = repr_days[yr][!, :weights]
            n_copy = min(length(available_weights), size(W_matrix, 1))
            W_matrix[:, scen_idx] .= 0.0
            W_matrix[1:n_copy, scen_idx] = available_weights[1:n_copy]
        end
        P = ones(length(scenarios)) / length(scenarios)
        for m in agents[:Cons]
            define_common_parameters!(mdict[m], run_data, ts, agents, repr_days, scenarios, fuel_prices, W_matrix, P)
            define_consumer_parameters!(mdict[m], merge(run_data["General"], run_data["Consumers"][m]), ts, repr_days, m, scenarios)
        end
        for m in agents[:Gen]
            define_common_parameters!(mdict[m], run_data, ts, agents, repr_days, scenarios, fuel_prices, W_matrix, P)
            define_generator_parameters!(mdict[m], merge(run_data["General"], run_data["Generators"][m]), ts, CfD["global_AF_dict"], m, repr_days, scenarios, fuel_prices)
        end
        EOM["nAgents"] = length(agents[:eom])
        CfD["nCfD"] = length(agents[:CfD])
        AO["nAO"] = length(agents[:AO])
        for m in agents[:Cons]
            build_consumer_agent!(mdict[m], CfD["global_AF_dict"], m, run_data, is_risk, CfD_market_active, CfDPool_market_active, AOPool_market_active, AO_market_active)
        end
        for m in agents[:Gen]
            if m in agents[:GensCfD] && m in agents[:GensAO]
                print("The generator should not be in both")
            elseif m in agents[:GensCfD] && CfD_market_active
                build_generator_agent_CfD!(mdict[m], m, run_data, CfD["global_AF_dict"], is_risk, CfD_market_active, CfDPool_market_active, AOPool_market_active, AO_market_active)
            elseif m in agents[:GensCfD] && CfDPool_market_active
                build_generator_agent_CfDPool!(mdict[m], m, run_data, CfD["global_AF_dict"], is_risk, CfD_market_active, CfDPool_market_active, AOPool_market_active, AO_market_active)
            elseif m in agents[:GensAO] && AOPool_market_active
                build_generator_agent_AOPool!(mdict[m], m, run_data, CfD["global_AF_dict"], is_risk, CfD_market_active, CfDPool_market_active, AOPool_market_active, AO_market_active)
            elseif m in agents[:GensAO] && AO_market_active
                build_generator_agent_AO!(mdict[m], m, is_risk)
            else
                build_generator_agent_EOM!(mdict[m], is_risk)
            end
        end
        results = Dict()
        ADMM = Dict()
        TO = TimerOutput()
        define_results!(merge(run_data["General"], run_data["ADMM"]), results, ADMM, agents, scenarios)
        diag_stamp = Dates.format(now(), "yyyymmdd_HHMMSS")
        mkpath(joinpath(home_dir, "Results", results_subdir_base))
        admm_diag_path = joinpath(home_dir, "Results", results_subdir_base, "ADMM_iteration_diagnostics_$(diag_stamp).csv")
        if CfD_market_active && AO_market_active
            ADMM_CfD_AO!(results, ADMM, EOM, mdict, agents, run_data, TO, is_risk; diagnostics_path=admm_diag_path)
        elseif CfDPool_market_active && AO_market_active
            ADMM_CfDPool_AO!(results, ADMM, EOM, mdict, agents, run_data, TO, is_risk; diagnostics_path=admm_diag_path)
        elseif CfD_market_active && AOPool_market_active
            ADMM_CfD_AOPool!(results, ADMM, EOM, mdict, agents, run_data, TO, is_risk; diagnostics_path=admm_diag_path)
        elseif CfDPool_market_active && AOPool_market_active
            ADMM_CfDPool_AOPool!(results, ADMM, EOM, mdict, agents, run_data, TO, is_risk; diagnostics_path=admm_diag_path)
        elseif CfD_market_active
            ADMM_CfD!(results, ADMM, EOM, mdict, agents, run_data, TO, is_risk; diagnostics_path=admm_diag_path)
        elseif CfDPool_market_active
            ADMM_CfDPool!(results, ADMM, EOM, mdict, agents, run_data, TO, is_risk; diagnostics_path=admm_diag_path)
        elseif AO_market_active
            ADMM_AO!(results, ADMM, EOM, mdict, agents, run_data, TO, is_risk, W_matrix; diagnostics_path=admm_diag_path)
        elseif AOPool_market_active
            ADMM_AOPool!(results, ADMM, EOM, mdict, agents, run_data, TO, is_risk; diagnostics_path=admm_diag_path)
        else
            ADMM_EOM!(results, ADMM, EOM, mdict, agents, run_data, TO, is_risk; diagnostics_path=admm_diag_path)
        end
        ADMM["walltime"] = TimerOutputs.tottime(TO) * 1e-9 / 60
        save_results(mdict, EOM, ADMM, results, run_data, agents, sens_str, CfD_market_active, CfDPool_market_active, AOPool_market_active, AO_market_active, is_risk;
            results_subdir = results_subdir_base, diagnostics_path = admm_diag_path, strike_price = strike_for_ao)
        println("        Required iterations: ", ADMM["n_iter"])
    end
end
println("")
println("All market runs finished.")
println("   ")

println(string("##############################################################################################"))