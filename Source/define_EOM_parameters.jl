function define_EOM_parameters!(EOM::Dict, data::Dict, ts::Dict, repr_days::Dict, scenarios::Dict)
    # Timeseries demand and representative day weights
    n_timesteps = Int(data["General"]["nTimesteps"])
    n_repr_days_cfg = Int(data["General"]["nReprDays"])
    EOM["D"] = Array{Float64}(undef, n_timesteps, n_repr_days_cfg, length(scenarios))
    EOM["W"] = Dict()

    # Fill demand for each scenario (map back to source year)
    for (scen_idx, scen) in scenarios
        year_idx = scen[:year]
        cols = names(ts[year_idx])
        load_col = nothing
        for c in cols
            c_norm = lowercase(strip(replace(String(c), "\ufeff" => "")))
            if c_norm == "load"
                load_col = c
                break
            end
        end
        load_col === nothing && error("Required column LOAD not found for scenario year index $year_idx. Available columns: $(join(string.(cols), ", "))")

        periods = repr_days[year_idx][!, :periods]
        weights = repr_days[year_idx][!, :weights]
        n_repr_days_available = length(periods)
        n_repr_days_used = min(n_repr_days_cfg, n_repr_days_available)

        if n_repr_days_available < n_repr_days_cfg
            @warn "nReprDays in config ($n_repr_days_cfg) exceeds available representative days ($n_repr_days_available) for scenario index $scen_idx; using first $n_repr_days_used day(s)."
        end

        # Build demand block using the available representative days.
        demand_block = [
            begin
                row_idx = round(Int, n_timesteps * (periods[jd] - 1) + jh)
                raw_demand = ts[year_idx][row_idx, load_col]
                raw_demand / 10000
            end
            for jh = 1:n_timesteps, jd = 1:n_repr_days_used
        ]
        EOM["D"][:, :, scen_idx] .= 0.0
        EOM["D"][:, 1:n_repr_days_used, scen_idx] = demand_block

        EOM["W"][scen_idx] = Dict(jd => (jd <= n_repr_days_used ? weights[jd] : 0.0) for jd = 1:n_repr_days_cfg)
    end

    return EOM
end
