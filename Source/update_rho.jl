function update_rho_EOM!(ADMM::Dict, iter::Int64)
    if mod(iter, 1) == 0
        r_primal = ADMM["Residuals"]["Primal"]["EOM"][end]
        r_dual   = ADMM["Residuals"]["Dual"]["EOM"][end]
        tol      = ADMM["Tolerance"]["EOM"]
        ρ_cur    = ADMM["ρ"]["EOM"][end]
        r_max    = max(r_primal, r_dual)


        if r_primal > 10 * r_dual
            push!(ADMM["ρ"]["EOM"], min(100000, 1.1 * ρ_cur))
        elseif r_dual > 10 * r_primal
            push!(ADMM["ρ"]["EOM"], max(0.1, ρ_cur / 1.1))
        else
            push!(ADMM["ρ"]["EOM"], ρ_cur)
        end
    end
end


function update_rho_CfD!(ADMM::Dict, iter::Int64)
    if mod(iter, 1) == 0
        r_primal = ADMM["Residuals"]["Primal"]["EOM"][end]
        r_dual   = ADMM["Residuals"]["Dual"]["EOM"][end]
        tol      = ADMM["Tolerance"]["EOM"]
        ρ_cur    = ADMM["ρ"]["EOM"][end]
        r_max    = max(r_primal, r_dual)


        if r_primal > 10 * r_dual
            push!(ADMM["ρ"]["EOM"], min(100000, 1.1 * ρ_cur))
        elseif r_dual > 10 * r_primal
            push!(ADMM["ρ"]["EOM"], max(0.1, ρ_cur / 1.1))
        else
            push!(ADMM["ρ"]["EOM"], ρ_cur)
        end

        tol_cfd = ADMM["Tolerance"]["CfD"]
        for (pair, ρ_history) in ADMM["ρ"]["CfD"]
            r_primal = ADMM["Residuals"]["Primal"]["CfD"][pair][end]
            r_dual   = ADMM["Residuals"]["Dual"]["CfD"][pair][end]
            ρ_new = ρ_history[end]

            if r_primal > 15 * r_dual
                ρ_new = min(1000, 1.05 * ρ_history[end])
            elseif r_dual > 15 * r_primal
                ρ_new = max(0.1, ρ_history[end] / 1.05)
            else
                ρ_new = ρ_history[end]
            end

            push!(ADMM["ρ"]["CfD"][pair], ρ_new)
        end
    end
end


function update_rho_AOPool!(ADMM::Dict, iter::Int64)
    if mod(iter, 1) == 0
        r_primal = ADMM["Residuals"]["Primal"]["EOM"][end]
        r_dual   = ADMM["Residuals"]["Dual"]["EOM"][end]
        ρ_cur    = ADMM["ρ"]["EOM"][end]

        if r_primal > 10 * r_dual
            push!(ADMM["ρ"]["EOM"], min(100000, 1.1 * ρ_cur))
        elseif r_dual > 10 * r_primal
            push!(ADMM["ρ"]["EOM"], max(0.1, ρ_cur / 1.1))
        else
            push!(ADMM["ρ"]["EOM"], ρ_cur)
        end

        r_primal_pool = ADMM["Residuals"]["Primal"]["AOPool"][end]
        r_dual_pool   = ADMM["Residuals"]["Dual"]["AOPool"][end]
        ρ_cur_pool    = ADMM["ρ"]["AOPool"][end]
        if r_primal_pool > 10 * r_dual_pool
            push!(ADMM["ρ"]["AOPool"], min(100000, 1.1 * ρ_cur_pool))
        elseif r_dual_pool > 10 * r_primal_pool
            push!(ADMM["ρ"]["AOPool"], max(0.1, ρ_cur_pool / 1.1))
        else
            push!(ADMM["ρ"]["AOPool"], ρ_cur_pool)
        end
    end
end

function update_rho_CfDPool!(ADMM::Dict, iter::Int64)
    if mod(iter, 1) == 0
        r_primal = ADMM["Residuals"]["Primal"]["EOM"][end]
        r_dual   = ADMM["Residuals"]["Dual"]["EOM"][end]
        tol      = ADMM["Tolerance"]["EOM"]
        ρ_cur    = ADMM["ρ"]["EOM"][end]
        r_max    = max(r_primal, r_dual)


        if r_primal > 10 * r_dual
            push!(ADMM["ρ"]["EOM"], min(100000, 1.1 * ρ_cur))
        elseif r_dual > 10 * r_primal
            push!(ADMM["ρ"]["EOM"], max(0.1, ρ_cur / 1.1))
        else
            push!(ADMM["ρ"]["EOM"], ρ_cur)
        end


        r_primal_pool = ADMM["Residuals"]["Primal"]["CfDPool"][end]
        r_dual_pool   = ADMM["Residuals"]["Dual"]["CfDPool"][end]
        ρ_cur_pool    = ADMM["ρ"]["CfDPool"][end]
        if r_primal_pool > 10 * r_dual_pool
            push!(ADMM["ρ"]["CfDPool"], min(100000, 1.1 * ρ_cur_pool))
        elseif r_dual_pool > 10 * r_primal_pool
            push!(ADMM["ρ"]["CfDPool"], max(0.1, ρ_cur_pool / 1.1))
        else
            push!(ADMM["ρ"]["CfDPool"], ρ_cur_pool)
        end
    end
end

function update_rho_CfDPool_AO!(ADMM::Dict, iter::Int64)
    if mod(iter, 1) != 0
        return
    end
    r_primal = ADMM["Residuals"]["Primal"]["EOM"][end]
    r_dual   = ADMM["Residuals"]["Dual"]["EOM"][end]
    ρ_cur    = ADMM["ρ"]["EOM"][end]
    if r_primal > 10 * r_dual
        push!(ADMM["ρ"]["EOM"], min(100000, 1.1 * ρ_cur))
    elseif r_dual > 10 * r_primal
        push!(ADMM["ρ"]["EOM"], max(0.1, ρ_cur / 1.1))
    else
        push!(ADMM["ρ"]["EOM"], ρ_cur)
    end
    r_primal_pool = ADMM["Residuals"]["Primal"]["CfDPool"][end]
    r_dual_pool   = ADMM["Residuals"]["Dual"]["CfDPool"][end]
    ρ_cur_pool    = ADMM["ρ"]["CfDPool"][end]
    if r_primal_pool > 10 * r_dual_pool
        push!(ADMM["ρ"]["CfDPool"], min(100000, 1.1 * ρ_cur_pool))
    elseif r_dual_pool > 10 * r_primal_pool
        push!(ADMM["ρ"]["CfDPool"], max(0.1, ρ_cur_pool / 1.1))
    else
        push!(ADMM["ρ"]["CfDPool"], ρ_cur_pool)
    end
    for (pair, ρ_history) in ADMM["ρ"]["AO"]
        r_p = ADMM["Residuals"]["Primal"]["AO"][pair][end]
        r_d = ADMM["Residuals"]["Dual"]["AO"][pair][end]
        ρ_new = ρ_history[end]
        if r_p > 15 * r_d
            ρ_new = min(1000, 1.05 * ρ_history[end])
        elseif r_d > 15 * r_p
            ρ_new = max(0.1, ρ_history[end] / 1.05)
        end
        push!(ADMM["ρ"]["AO"][pair], ρ_new)
    end
end

"""EOM + bilateral CfD (per pair) + AO pool (scalar ρ)."""
function update_rho_CfD_AOPool!(ADMM::Dict, iter::Int64)
    if mod(iter, 1) != 0
        return
    end
    r_primal = ADMM["Residuals"]["Primal"]["EOM"][end]
    r_dual   = ADMM["Residuals"]["Dual"]["EOM"][end]
    ρ_cur    = ADMM["ρ"]["EOM"][end]
    if r_primal > 10 * r_dual
        push!(ADMM["ρ"]["EOM"], min(100000, 1.1 * ρ_cur))
    elseif r_dual > 10 * r_primal
        push!(ADMM["ρ"]["EOM"], max(0.1, ρ_cur / 1.1))
    else
        push!(ADMM["ρ"]["EOM"], ρ_cur)
    end
    for (pair, ρ_history) in ADMM["ρ"]["CfD"]
        r_p = ADMM["Residuals"]["Primal"]["CfD"][pair][end]
        r_d = ADMM["Residuals"]["Dual"]["CfD"][pair][end]
        ρ_new = if r_p > 15 * r_d
            min(1000, 1.05 * ρ_history[end])
        elseif r_d > 15 * r_p
            max(0.1, ρ_history[end] / 1.05)
        else
            ρ_history[end]
        end
        push!(ADMM["ρ"]["CfD"][pair], ρ_new)
    end
    r_primal_pool = ADMM["Residuals"]["Primal"]["AOPool"][end]
    r_dual_pool   = ADMM["Residuals"]["Dual"]["AOPool"][end]
    ρ_cur_pool    = ADMM["ρ"]["AOPool"][end]
    if r_primal_pool > 10 * r_dual_pool
        push!(ADMM["ρ"]["AOPool"], min(100000, 1.1 * ρ_cur_pool))
    elseif r_dual_pool > 10 * r_primal_pool
        push!(ADMM["ρ"]["AOPool"], max(0.1, ρ_cur_pool / 1.1))
    else
        push!(ADMM["ρ"]["AOPool"], ρ_cur_pool)
    end
end

"""EOM + CfD pool + AO pool (two scalar ρ updates besides EOM)."""
function update_rho_CfDPool_AOPool!(ADMM::Dict, iter::Int64)
    if mod(iter, 1) != 0
        return
    end
    r_primal = ADMM["Residuals"]["Primal"]["EOM"][end]
    r_dual   = ADMM["Residuals"]["Dual"]["EOM"][end]
    ρ_cur    = ADMM["ρ"]["EOM"][end]
    if r_primal > 10 * r_dual
        push!(ADMM["ρ"]["EOM"], min(100000, 1.1 * ρ_cur))
    elseif r_dual > 10 * r_primal
        push!(ADMM["ρ"]["EOM"], max(0.1, ρ_cur / 1.1))
    else
        push!(ADMM["ρ"]["EOM"], ρ_cur)
    end
    r_primal_cfd = ADMM["Residuals"]["Primal"]["CfDPool"][end]
    r_dual_cfd   = ADMM["Residuals"]["Dual"]["CfDPool"][end]
    ρ_cur_cfd    = ADMM["ρ"]["CfDPool"][end]
    if r_primal_cfd > 10 * r_dual_cfd
        push!(ADMM["ρ"]["CfDPool"], min(100000, 1.1 * ρ_cur_cfd))
    elseif r_dual_cfd > 10 * r_primal_cfd
        push!(ADMM["ρ"]["CfDPool"], max(0.1, ρ_cur_cfd / 1.1))
    else
        push!(ADMM["ρ"]["CfDPool"], ρ_cur_cfd)
    end
    r_primal_ao = ADMM["Residuals"]["Primal"]["AOPool"][end]
    r_dual_ao   = ADMM["Residuals"]["Dual"]["AOPool"][end]
    ρ_cur_ao    = ADMM["ρ"]["AOPool"][end]
    if r_primal_ao > 10 * r_dual_ao
        push!(ADMM["ρ"]["AOPool"], min(100000, 1.1 * ρ_cur_ao))
    elseif r_dual_ao > 10 * r_primal_ao
        push!(ADMM["ρ"]["AOPool"], max(0.1, ρ_cur_ao / 1.1))
    else
        push!(ADMM["ρ"]["AOPool"], ρ_cur_ao)
    end
end

function update_rho_AO!(ADMM::Dict, iter::Int64)
    if mod(iter, 1) == 0
        r_primal = ADMM["Residuals"]["Primal"]["EOM"][end]
        r_dual   = ADMM["Residuals"]["Dual"]["EOM"][end]
        tol      = ADMM["Tolerance"]["EOM"]
        ρ_cur    = ADMM["ρ"]["EOM"][end]

        if r_primal > 10 * r_dual
            push!(ADMM["ρ"]["EOM"], min(100000, 1.1 * ρ_cur))
        elseif r_dual > 10 * r_primal
            push!(ADMM["ρ"]["EOM"], max(0.1, ρ_cur / 1.1))
        else
            push!(ADMM["ρ"]["EOM"], ρ_cur)
        end

        # --- AO: update ρ individually for each pair ---
        tol_ao = ADMM["Tolerance"]["AO"]
        for (pair, ρ_history) in ADMM["ρ"]["AO"]
            r_primal = ADMM["Residuals"]["Primal"]["AO"][pair][end]
            r_dual   = ADMM["Residuals"]["Dual"]["AO"][pair][end]

            if r_primal > 15 * r_dual
                ρ_new = min(1000, 1.05 * ρ_history[end])
            elseif r_dual > 15 * r_primal
                ρ_new = max(0.1, ρ_history[end] / 1.05)
            else
                ρ_new = ρ_history[end]
            end

            push!(ADMM["ρ"]["AO"][pair], ρ_new)
        end
    end
end

# EOM + CfD + AO
function update_rho_CfD_AO!(ADMM::Dict, iter::Int64)
    if mod(iter, 1) == 0
        r_primal = ADMM["Residuals"]["Primal"]["EOM"][end]
        r_dual   = ADMM["Residuals"]["Dual"]["EOM"][end]
        tol      = ADMM["Tolerance"]["EOM"]
        ρ_cur    = ADMM["ρ"]["EOM"][end]

        if r_primal <= tol && r_dual > tol
            push!(ADMM["ρ"]["EOM"], max(0.1, ρ_cur / 1.25))
        elseif r_primal > 5 * r_dual
            push!(ADMM["ρ"]["EOM"], min(100000, 1.1 * ρ_cur))
        elseif r_dual > 5 * r_primal
            push!(ADMM["ρ"]["EOM"], max(0.1, ρ_cur / 1.1))
        elseif max(r_primal, r_dual) > tol && max(r_primal, r_dual) <= 10 * tol && r_primal >= r_dual / 5
            push!(ADMM["ρ"]["EOM"], min(100000, 1.05 * ρ_cur))
        elseif max(r_primal, r_dual) > 10 * tol && max(r_primal, r_dual) <= 2.0 && r_primal >= r_dual / 5
            push!(ADMM["ρ"]["EOM"], min(100000, 1.02 * ρ_cur))
        else
            push!(ADMM["ρ"]["EOM"], ρ_cur)
        end

        tol_cfd = ADMM["Tolerance"]["CfD"]
        for (pair, ρ_history) in ADMM["ρ"]["CfD"]
            r_primal = ADMM["Residuals"]["Primal"]["CfD"][pair][end]
            r_dual   = ADMM["Residuals"]["Dual"]["CfD"][pair][end]
            ρ_new = ρ_history[end]
            if r_primal <= tol_cfd && r_dual > tol_cfd
                ρ_new = max(0.1, ρ_history[end] / 1.25)
            elseif r_primal > 5 * r_dual
                ρ_new = min(1000, 1.1 * ρ_history[end])
            elseif r_dual > 5 * r_primal
                ρ_new = max(0.1, ρ_history[end] / 1.1)
            elseif max(r_primal, r_dual) > tol_cfd && max(r_primal, r_dual) <= 10 * tol_cfd && r_primal >= r_dual / 5
                ρ_new = min(1000, 1.05 * ρ_history[end])
            elseif max(r_primal, r_dual) > 10 * tol_cfd && max(r_primal, r_dual) <= 2.0 && r_primal >= r_dual / 5
                ρ_new = min(1000, 1.02 * ρ_history[end])
            end
            push!(ADMM["ρ"]["CfD"][pair], ρ_new)
        end

        tol_ao = ADMM["Tolerance"]["AO"]
        for (pair, ρ_history) in ADMM["ρ"]["AO"]
            r_primal = ADMM["Residuals"]["Primal"]["AO"][pair][end]
            r_dual   = ADMM["Residuals"]["Dual"]["AO"][pair][end]
            ρ_new = ρ_history[end]
            if r_primal <= tol_ao && r_dual > tol_ao
                ρ_new = max(0.1, ρ_history[end] / 1.25)
            elseif r_primal > 5 * r_dual
                ρ_new = min(1000, 1.1 * ρ_history[end])
            elseif r_dual > 5 * r_primal
                ρ_new = max(0.1, ρ_history[end] / 1.1)
            elseif max(r_primal, r_dual) > tol_ao && max(r_primal, r_dual) <= 10 * tol_ao && r_primal >= r_dual / 5
                ρ_new = min(1000, 1.05 * ρ_history[end])
            elseif max(r_primal, r_dual) > 10 * tol_ao && max(r_primal, r_dual) <= 2.0 && r_primal >= r_dual / 5
                ρ_new = min(1000, 1.02 * ρ_history[end])
            end
            push!(ADMM["ρ"]["AO"][pair], ρ_new)
        end
    end
end