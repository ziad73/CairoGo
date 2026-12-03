"""CairoGo V4 decision policy  (contract: DECISION_NOTES.md)

    python policy.py --input requests.csv --predictions predictions.csv --output decisions.csv [--policy proposed] [--summary dashboard/summary.json]

  requests.csv     columns of holdout_inputs.csv (raw requests, any number of rows)
  predictions.csv  trip_id,p_fail  = the output of YOUR predict.py on the same requests
  decisions.csv    trip_id,action,p_fail,completed_trips,est_loss,est_benefit   (one row per request)

Reads only files next to this script: DECISION_RULES.json (copy it unchanged from the common zip) and
customer_history.csv (customer_id,completed_trips) that you build from trips.csv + recent_labelled.csv.
No network, no installs, no writes except --output / --summary. Must be deterministic.
"""
import argparse, json, math, os
import numpy as np, pandas as pd

# read the decision rules json file and extracts the cost and effectiveness of each action
HERE = os.path.dirname(os.path.abspath(__file__))
RULES = json.load(open(os.path.join(HERE, "DECISION_RULES.json")))
ACTIONS = list(RULES["actions"])
COST = {a: RULES["actions"][a]["cost"] for a in ACTIONS}
EFF = {a: RULES["actions"][a]["effectiveness"] for a in ACTIONS}

# the capacity of the number of requests that can be processed
def capacity(n): return int(math.floor(RULES["capacity_share"] * n + 1e-9))      # complete - do not change
def budget(n): return RULES["budget_per_request"] * n                              # complete - do not change

# check if an action is eligible , reassign has a condition that wait time is known and must be greater than 5
def eligible(req, action):                                                         # complete - do not change
    if action == "REASSIGN_DRIVER":
        e = pd.to_numeric(req.eta_estimate_min, errors="coerce"); return (e.notna() & (e > 5)).to_numpy()
    return np.ones(len(req), dtype=bool)


# sort the scores descendingly, if two tie scores take smaller id first
def order(score, trip_id):                                                          # complete: published tie-break
    return np.lexsort((np.asarray(trip_id), -np.asarray(score)))


# work out each request's completed trips and estimated loss
def est_loss(req, history):
    """Estimated failure loss in EGP for every request (see DECISION_RULES.json 'loss')."""
    trips = req["customer_id"].map(history).fillna(0)  # look up the customer's completed trips, unknown customer -> 0
    trips = trips.clip(upper=RULES["loss"]["trip_cap"]).astype(int)  # stop at 15 trips
    loss = (RULES["loss"]["base_loss"]  # then calculate loss starting from the base of 50 egp
            + RULES["loss"]["per_completed_trip"] * trips)  # add 10 egp for every completed trip
    return trips.to_numpy(), loss.to_numpy(float)  # return one array of trips and one array of losses


# calculate the estimated incremental benefit
def eib(p, loss, action):
    """Estimated incremental benefit of one action: p_fail * effectiveness * loss - cost (NO_ACTION = 0)."""
    p = np.asarray(p, dtype=float)  # make sure the failure probabilities are floats
    loss = np.asarray(loss, dtype=float)  # make sure the losses are floats
    if action == "NO_ACTION":  # doing nothing is the reference point
        return np.zeros(len(p))  # so its benefit is always zero
    return p * EFF[action] * loss - COST[action]


def no_action(req, p, loss): return np.array(["NO_ACTION"] * len(req), dtype=object)   # baseline 1 (complete)


# baseline 2: call the riskiest customers only
def top_risk_contact(req, p, loss):
    """Baseline 2: the floor(15% N) highest p_fail requests get CONTACT_CUSTOMER, everything else NO_ACTION."""
    actions = np.array(["NO_ACTION"] * len(req), dtype=object)  # start with no action
    k = capacity(len(req))  # get the number of actions the 15 percent rule allows
    actions[order(p, req["trip_id"])[:k]] = "CONTACT_CUSTOMER"  # give the k highest risks a call
    return actions  # return one action per request


# pick the best affordable action for each request
def best_action(req, p, loss, lam=0.0):
    """For each request: the eligible action with the highest positive EIB - lam * cost (NO_ACTION if none)."""
    actions = np.array(["NO_ACTION"] * len(req), dtype=object)  # start with no action everywhere
    best_value = np.zeros(len(req))
    for act in [a for a in ACTIONS if a != "NO_ACTION"]:  # try the three actions
        value = eib(p, loss, act) - lam * COST[act]  # calculate the benefit
        take = eligible(req, act) & (value > best_value)  # check if the benefit is positive and has the best value
        actions[take] = act  # store the action
        best_value[take] = value[take]  # store the new best score
    return actions  # return one action per request


# baseline 3: best action per request, then fill by benefit
def cost_aware(req, p, loss):
    """Baseline 3: each request's best positive-EIB action; take requests by that EIB (published order) until capacity;
    skip a request whose action no longer fits the remaining budget (no downgrade)."""
    n = len(req)  # number of requests in this batch
    actions = np.array(["NO_ACTION"] * n, dtype=object)  # start with no action everywhere
    best = best_action(req, p, loss)  # each request's best positive-benefit action
    value = np.array([eib([p[i]], [loss[i]], best[i])[0]  # the benefit of that action
    if best[i] != "NO_ACTION" else 0.0 for i in range(n)])  # benefit is zero if no action
    remaining, used, cap = budget(n), 0, capacity(n)
    for i in order(value, req["trip_id"]):  # highest benefit first, ties by trip id
        if used >= cap or value[i] <= 0:  # stop when capacity is full or benefits run out
            break
        act = best[i]  # the action this request wants
        if COST[act] <= remaining:  # only take it if there is enough budget
            actions[i] = act
            remaining -= COST[act]  # subtract its cost from the budget
            used += 1  # count one more action
    return actions  # return one action per request


def proposed(req, p, loss):
    """YOUR policy. It must respect every constraint. It does not have to beat the baselines (explain honestly if it does not)."""
    # TODO: design your own policy (example idea: put a price lam on each EGP of budget)
    """Our policy: charge a pretend price of 0.2 EGP per 1 EGP of budget, then fill by real benefit."""
    n = len(req)  # number of requests in this batch
    actions = np.array(["NO_ACTION"] * n, dtype=object)
    lam = 0.2  # act as an extra penalty
    best = best_action(req, p, loss, lam=lam)  # best action after charging that price
    value = np.array([eib([p[i]], [loss[i]], best[i])[0]  # benefit of the chosen action
    if best[i] != "NO_ACTION" else 0.0 for i in range(n)])  # zero when there is no action
    remaining, used, cap = budget(n), 0, capacity(n)  # money left, actions used, action limit
    for i in order(value, req["trip_id"]):  # highest real benefit first, ties by trip id
        if used >= cap or value[i] <= 0:  # stop when capacity is full or benefits run out
            break
        for act in (best[i], "CONTACT_CUSTOMER"):  # try the chosen action, then the cheap fallback
            if act == "NO_ACTION" or not eligible(req, act)[i]:
                continue
            if eib([p[i]], [loss[i]], act)[0] <= 0:  # skip actions that would lose money
                continue
            if COST[act] <= remaining:  # only take it if the budget still covers it
                actions[i] = act
                remaining -= COST[act]
                used += 1
                break
    return actions

POLICIES = {"no_action": no_action, "top_risk_contact": top_risk_contact, "cost_aware": cost_aware, "proposed": proposed}


# check the selected actions to make sure they follow the policy
def check(req, actions):                                                              # complete - do not change
    a = pd.Series(actions, dtype=object); bad = []
    if not a.isin(ACTIONS).all(): bad.append("unknown action")
    for x in ACTIONS:
        if ((a == x).to_numpy() & ~eligible(req, x)).any(): bad.append(f"{x} used on an ineligible request")
    if (a != "NO_ACTION").sum() > capacity(len(req)): bad.append("over capacity")
    if sum(COST.get(x, 0) for x in a) > budget(len(req)) + 1e-9: bad.append("over budget")
    if bad: raise SystemExit("policy violates constraints: " + "; ".join(bad))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--input", required=True); ap.add_argument("--predictions", required=True)
    ap.add_argument("--output", required=True); ap.add_argument("--policy", default="proposed", choices=list(POLICIES)); ap.add_argument("--summary")
    x = ap.parse_args()
    req = pd.read_csv(x.input).reset_index(drop=True); pr = pd.read_csv(x.predictions)
    p = req[["trip_id"]].merge(pr, on="trip_id", how="left").p_fail.to_numpy(float)
    if np.isnan(p).any() or not ((p >= 0) & (p <= 1)).all(): raise SystemExit("predictions must give a p_fail in [0,1] for every request")
    hist = pd.read_csv(os.path.join(HERE, "customer_history.csv")).set_index("customer_id").completed_trips
    trips, loss = est_loss(req, hist)
    actions = POLICIES[x.policy](req, p, loss); check(req, actions)
    ben = np.array([0.0 if a == "NO_ACTION" else float(eib([p[i]], [loss[i]], a)[0]) for i, a in enumerate(actions)])
    out = pd.DataFrame({"trip_id": req.trip_id, "action": actions, "p_fail": p, "completed_trips": trips.astype(int), "est_loss": loss, "est_benefit": ben.round(6)})
    out.to_csv(x.output, index=False)
    if x.summary:
        s = {"n_requests": int(len(out)), "capacity": capacity(len(out)), "budget": budget(len(out)),
             "n_actions": int((out.action != "NO_ACTION").sum()), "actions_by_type": {a: int((out.action == a).sum()) for a in ACTIONS},
             "total_cost": float(sum(COST[a] for a in out.action)), "est_benefit_total": round(float(out.est_benefit.sum()), 2),
             "note": "estimated benefit under published assumptions - simulated, not observed profit"}
        json.dump(s, open(x.summary, "w"), indent=1)


if __name__ == "__main__":
    main()
