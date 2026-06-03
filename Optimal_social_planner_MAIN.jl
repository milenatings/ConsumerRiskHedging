## Topic: Optimal risk-averse social planner: ONE welfare maximization (no ADMM, no contracts).
# Author: Milena Tings
# Last update: March 2026
# Optimal risk-averse social planner: ONE welfare maximization (no ADMM, no contracts).

## 0. Set-up code
HPC = "NA" # NA (not applicable) or DelftBlue

#const home_dir = @__DIR__

if HPC == "DelftBlue"
    println(string("Number of threads: ", Threads.nthreads()))
end

println("Optimal social planner running (single welfare maximization)...")
using JuMP, Ipopt, MathOptInterface
const MOI = MathOptInterface
using DataFrames, CSV, YAML, DataStructures
using ProgressBars, Printf
using TimerOutputs
using Base.Threads: @spawn
using Base: split
using ArgParse
using Statistics
using Dates

# Include only what the social planner needs (no ADMM, no contract markets)
include(joinpath(home_dir, "Source", "define_EOM_parameters.jl"))
include(joinpath(home_dir, "Source", "define_social_planner_parameters.jl"))
include(joinpath(home_dir, "Source", "optimal_social_planner.jl"))

# ---------------------------------------------------------------------------
# Data common to all scenarios
# ---------------------------------------------------------------------------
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

CONFIG_FILE = "config_10consumers.yaml"
data = YAML.load_file(joinpath(home_dir, "Input", CONFIG_FILE))

ts = Dict()
repr_days = Dict()

# Choose data source: clustered representative days (many scenarios/days) or original (years × fuel)
USE_CLUSTERED_REPR_DAYS = true   # set true to use Input/clusteredrepresentativedays (decision_variables_short, resulting_profiles)

if USE_CLUSTERED_REPR_DAYS
    clustered_dir = joinpath(home_dir, "Input", "clusteredrepresentativedays")
    scenario_folders = sort([d for d in readdir(clustered_dir) if isdir(joinpath(clustered_dir, d))])
    if SMALL_TEST_CASE
        scenario_folders = scenario_folders[1:min(SMALL_TEST_N_SCENARIOS, length(scenario_folders))]
    end
    fuel_map = Dict("S1" => "Low", "S2" => "Mid", "S3" => "High")
    scenarios = Dict(scen_idx => Dict(
        :year => scen_idx,
        :scenario_name => name,
        :year_name => split(name, "_")[1],
        :fuel_scenario => get(fuel_map, split(name, "_")[2], split(name, "_")[2])
    ) for (scen_idx, name) in enumerate(scenario_folders))
    n_timesteps = 24
    for (scen_idx, folder) in enumerate(scenario_folders)
        subdir = joinpath(clustered_dir, folder)
        repr_df = CSV.read(joinpath(subdir, "decision_variables_short.csv"), DataFrame)
        if SMALL_TEST_CASE
            repr_df = repr_df[1:min(SMALL_TEST_N_REPR_DAYS, nrow(repr_df)), :]
        end
        n_repr_days = nrow(repr_df)
        repr_days[scen_idx] = repr_df
        profiles = CSV.read(joinpath(subdir, "resulting_profiles.csv"), DataFrame)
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
        repr_days[scen_idx][!, :periods] = collect(1:n_repr_days)
    end
    data["General"]["nReprDays"] = nrow(repr_days[1])
    data["General"]["nTimesteps"] = n_timesteps
    years = Dict(scen_idx => scenario_folders[scen_idx] for scen_idx in 1:length(scenario_folders))
    println("Clustered representative days: ", length(scenarios), " scenarios, ", data["General"]["nReprDays"], " repr days each.")
else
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

fuel_prices = CSV.read(joinpath(home_dir, "Input", "fuelprices.csv"), DataFrame, delim=";")
#scenario_overview = CSV.read(joinpath(home_dir, "overview_scenarios.csv"), DataFrame, delim=";")

if !isdir(joinpath(home_dir, "Results"))
    mkdir(joinpath(home_dir, "Results"))
end

# Scenario row for this run
scen_number = 1
println(" ")
println(string("######################  Scenario ", scen_number, "  #########################"))
data = YAML.load_file(joinpath(home_dir, "Input", CONFIG_FILE))
if SMALL_TEST_CASE
    _apply_small_test_overrides!(data, nrow(repr_days[1]), n_timesteps, SMALL_TEST_N_CONSUMERS)
end

# ---------------------------------------------------------------------------
# Agents: only consumers and generators (no CfD/AO/PPA for the planner)
# ---------------------------------------------------------------------------
is_risk = uppercase(data["General"]["risk"]) == "YES"
agents = Dict()
agents[:Gen] = [id for id in keys(data["Generators"])]
agents[:Cons] = [id for id in keys(data["Consumers"])]
agents[:all] = union(agents[:Gen], agents[:Cons])

# EOM system demand and weights
EOM = Dict()
define_EOM_parameters!(EOM, data, ts, repr_days, scenarios)
W_matrix = zeros(data["General"]["nReprDays"], length(scenarios))
for (scen_idx, scen) in scenarios
    yr = scen[:year]
    available_weights = repr_days[yr][!, :weights]
    n_copy = min(length(available_weights), size(W_matrix, 1))
    W_matrix[:, scen_idx] .= 0.0
    W_matrix[1:n_copy, scen_idx] = available_weights[1:n_copy]
end

# Global AF dict for generators (filled by define_social_planner_parameters!)
global_AF_dict = Dict{String, Array{Float64,3}}()

# ---------------------------------------------------------------------------
# One model: define parameters then build and solve the planner
# ---------------------------------------------------------------------------
beta_sweep = SMALL_TEST_CASE ? [1.0, 0.8, 0.6, 0.4, 0.2] : [1.0, 0.8, 0.6, 0.4, 0.2]
sens_str(beta::Float64) = "beta$(replace(string(beta), '.' => '_'))"
scenario_label = length(scenarios) == 27 ? "27scen" : "9scen"

for beta_val in beta_sweep
    println(" ")
    println(string("---- Solving social planner for beta = ", beta_val, " ----"))

    mod = Model(build_social_planner_optimizer())
    define_social_planner_parameters!(mod, data, ts, agents, repr_days, scenarios, fuel_prices, W_matrix, global_AF_dict)
    mod.ext[:parameters][:β] = beta_val
    optimal_social_planner!(mod, agents, data, global_AF_dict, is_risk, EOM)

# ---------------------------------------------------------------------------
# Report and save results
# ---------------------------------------------------------------------------
    println(" ")
    qcp_status = get(mod.ext, :qcp_status, termination_status(mod))
    if qcp_status in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED)
        println("Solution status: ", qcp_status)
        println("Objective value: ", mod.ext[:qcp_objective_value])
        # Write key results in the same folder style as market runs
        res_dir = joinpath(home_dir, "Results", scenario_label, "SocialPlanner")
        mkpath(res_dir)
        sens = sens_str(beta_val)
        vars = mod.ext[:variables]
        # Capacities
        cap_gen_df = DataFrame(Agent=String[], Type=String[], Installed_Capacity_MW=Float64[], PV_Capacity_MW=Union{Missing,Float64}[], Storage_Capacity_MWh=Union{Missing,Float64}[], Inverter_PV_Capacity_MW=Union{Missing,Float64}[], Inverter_Storage_Capacity_MW=Union{Missing,Float64}[])
        for r in agents[:Gen]
            push!(cap_gen_df, (r, "Generator", value(vars[:cap_gen][r])*1000, missing, missing, missing, missing))
        end
        pv_stor_df = DataFrame(Agent=String[], Type=String[], Installed_Capacity_MW=Union{Missing,Float64}[], PV_Capacity_MW=Float64[], Storage_Capacity_MWh=Float64[], Inverter_PV_Capacity_MW=Float64[], Inverter_Storage_Capacity_MW=Float64[])
        for c in agents[:Cons]
            push!(pv_stor_df, (c, "Consumer", missing, value(vars[:pv_cap][c])*1000, value(vars[:storage_cap][c])*1000, value(vars[:inverter_cap_pv][c])*1000, value(vars[:inverter_cap_s][c])*1000))
        end
        CSV.write(joinpath(res_dir, "Scenario_$(scen_number)_Capacities_$(sens)_SocialPlanner_withrisk.csv"), vcat(cap_gen_df, pv_stor_df), delim=";")
        # Welfare per scenario
        if haskey(mod.ext[:expressions], :system_welfare)
            sw = mod.ext[:expressions][:system_welfare]
            welfare_df = DataFrame(Scenario=Int[], Welfare=Float64[])
            for jy in mod.ext[:sets][:JY]
                push!(welfare_df, (jy, value(sw[jy])))
            end
            CSV.write(joinpath(res_dir, "Scenario_$(scen_number)_welfare_per_scenario_$(sens)_SocialPlanner.csv"), welfare_df, delim=";")
            CSV.write(joinpath(res_dir, "welfare_per_scenario_$(sens).csv"), welfare_df, delim=";")
        end

        # Time-dependent planner outputs + EOM market clearing prices (duals of market balance)
        JH = mod.ext[:sets][:JH]
        JD = mod.ext[:sets][:JD]
        JY = mod.ext[:sets][:JY]
        vars = mod.ext[:variables]
        market_duals = mod.ext[:duals][:market_balance]
        W = mod.ext[:parameters][:W]
        P = mod.ext[:parameters][:P]
        n_hours = length(JH)
        n_days = length(JD)
        n_scenarios = length(JY)
        total_timesteps = n_hours * n_days * n_scenarios

        timestep_idx = repeat(collect(JH), n_days * n_scenarios)
        day_idx = repeat(repeat(collect(JD), inner=n_hours), n_scenarios)
        scenario_idx = repeat(collect(JY), inner=n_hours * n_days)

        # EOM prices: KKT multipliers of market_balance from the Ipopt welfare solve.
        # Dual is in million €/GWh; export as €/MWh. Welfare is W-weighted but balance is not, so the raw
        # dual scales with repr-day weight W[jd,jy]. Divide by W for ADMM-comparable spot prices (λ_EOM).
        price_weighted_flat = [
            1000 * market_duals[(jh, jd, jy)]
            for jy in JY for jd in JD for jh in JH
        ]
        price_spot_flat = [
            1000 * market_duals[(jh, jd, jy)] / (max(W[jd, jy], 1e-12) * P[jy])
            for jy in JY for jd in JD for jh in JH
        ]
        demand_flat = [1000 * EOM["D"][jh, jd, jy] for jy in JY for jd in JD for jh in JH]

        mat_output = hcat(
            timestep_idx,
            day_idx,
            scenario_idx,
            price_weighted_flat,
            price_spot_flat,
            demand_flat,
        )
        headers = [
            "Timestep", "Day", "Scenario",
            "Price_EOM_weighted_dual_EUR_per_MWh", "Price_EOM_EUR_per_MWh", "Demand_MWh",
        ]

        # Generator dispatch: GWh -> MWh
        for r in agents[:Gen]
            g_flat = [1000 * value(vars[:g_gen][r][jh, jd, jy]) for jy in JY for jd in JD for jh in JH]
            mat_output = hcat(mat_output, g_flat)
            push!(headers, "G_$r")
        end

        # Consumer time-series variables: GWh -> MWh
        for c in agents[:Cons]
            gpv_flat = [1000 * value(vars[:gpv][c][jh, jd, jy]) for jy in JY for jd in JD for jh in JH]
            dela_flat = [1000 * value(vars[:d_ELA][c][jh, jd, jy]) for jy in JY for jd in JD for jh in JH]
            dvoll_flat = [1000 * value(vars[:d_VOLL][c][jh, jd, jy]) for jy in JY for jd in JD for jh in JH]
            ch_flat = [1000 * value(vars[:ch][c][jh, jd, jy]) for jy in JY for jd in JD for jh in JH]
            dis_flat = [1000 * value(vars[:dis][c][jh, jd, jy]) for jy in JY for jd in JD for jh in JH]
            e_flat = [1000 * value(vars[:e][c][jh, jd, jy]) for jy in JY for jd in JD for jh in JH]
            woff_flat = [1000 * value(vars[:w_off_p][c][jh, jd, jy]) for jy in JY for jd in JD for jh in JH]
            winj_flat = [1000 * value(vars[:w_inj_p][c][jh, jd, jy]) for jy in JY for jd in JD for jh in JH]

            mat_output = hcat(
                mat_output,
                gpv_flat, dela_flat, dvoll_flat, ch_flat,
                dis_flat, e_flat, woff_flat, winj_flat,
            )
            d_ela_max_flat = [1000 * mod.ext[:planner][:consumers][:d_ELA_max][c][jh, jd, jy] for jy in JY for jd in JD for jh in JH]
            d_voll_max_flat = [1000 * mod.ext[:planner][:consumers][:d_VOLL_max][c][jh, jd, jy] for jy in JY for jd in JD for jh in JH]
            mat_output = hcat(mat_output, d_ela_max_flat, d_voll_max_flat)
            append!(headers, [
                "gpv_$(c)_MWh", "d_ELA_$(c)_MWh", "d_VOLL_$(c)_MWh", "ch_$(c)_MWh",
                "dis_$(c)_MWh", "e_$(c)_MWh", "w_off_$(c)_MWh", "w_inj_$(c)_MWh",
                "d_ELA_max_$(c)_MWh", "d_VOLL_max_$(c)_MWh",
            ])
        end

        time_dep_df = DataFrame(mat_output, headers)
        CSV.write(joinpath(res_dir, "Scenario_$(scen_number)_EOMresults_$(sens)_SocialPlanner_withrisk.csv"), time_dep_df, delim=";")
        CSV.write(joinpath(res_dir, "time_dependent_results_with_prices_$(sens).csv"), time_dep_df, delim=";")

        # overview_results.csv aligned with market folders
        overview_path = joinpath(res_dir, "overview_results.csv")
        overview_df = DataFrame(
            Sensitivity=[sens],
            ADMM_Iterations=[1],
            Walltime_min=[0.0],
            EOM_Primal_Residual_MWh=[0.0],
            EOM_Dual_Residual_MWh=[0.0],
        )
        CSV.write(overview_path, overview_df, delim=";", append=true)
        println("Results written to ", res_dir, " for ", sens)
    else
        println("Solver did not find optimal solution: ", qcp_status)
    end
end
println(string("##############################################################################################"))
