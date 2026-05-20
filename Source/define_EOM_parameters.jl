function define_EOM_parameters!(EOM::Dict, data::Dict, ts::Dict, repr_days::Dict, scenarios::Dict)
    # Timeseries demand and representative day weights
    EOM["D"] = Array{Float64}(undef, data["General"]["nTimesteps"], data["General"]["nReprDays"], length(scenarios))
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

        EOM["D"][:, :, scen_idx] = [
            begin
                row_idx = round(Int, data["General"]["nTimesteps"] * (repr_days[year_idx][!, :periods][jd] - 1) + jh)
                raw_demand = ts[year_idx][row_idx, load_col]
                raw_demand / 10000
            end
            for jh = 1:data["General"]["nTimesteps"], jd = 1:data["General"]["nReprDays"]
        ]

        EOM["W"][scen_idx] = Dict(jd => repr_days[year_idx][!, :weights][jd] for jd = 1:data["General"]["nReprDays"])
    end

    return EOM
end
