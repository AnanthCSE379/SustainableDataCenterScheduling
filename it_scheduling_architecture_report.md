# IT-Side GPU Job Scheduling Architecture Report
**Dataset:** Marconi 100 (`jobs_pm100_21_04.parquet`)  
**Scope:** IT / Workload Scheduling Side (Decoupled from Cooling Loop)

---

## 1. Optimization Objective: Quality of Service (QoS)

The QoS objective evaluates scheduler performance using Bounded Slowdown (BSD) with a minimum runtime stabilization parameter tau = 60 seconds:

```
BSD_i = max( (end_time_i - submit_time_i) / max(run_time_i, 60), 1.0 )
```

### Direct Column Mapping & Definitions
* `submit_time_i`: Timestamp when job J_i enters the SLURM queue (`submit_time`).
* `start_time_i`: Timestamp when job J_i begins execution on physical nodes (`start_time`).
* `end_time_i`: Timestamp when job J_i terminates (`end_time`).
* `run_time_i`: Job execution duration in seconds (`run_time`):
  ```
  run_time_i = end_time_i - start_time_i
  ```
* `wait_time_i`: Queue waiting delay:
  ```
  wait_time_i = start_time_i - submit_time_i
  ```

The total turnaround (sojourn) time T_i is given by:

```
Total Turnaround Time = end_time_i - submit_time_i = wait_time_i + run_time_i
```

### Empirical Justification for tau = 60 seconds
Across all 84,796 jobs in the dataset:
* **45.15% of all jobs have `run_time` <= 60 seconds** (14,051 jobs run for exactly 1 second).
* Without `tau`, a 1-second job that waits 1 hour (3,600s) has an unbounded slowdown:
  ```
  Slowdown = (3600 + 1) / 1 = 3601.0
  ```
* With `tau = 60s`, that extreme outlier is stabilized:
  ```
  BSD = (3600 + 1) / max(1, 60) = 60.01
  ```
This prevents gradient explosion during reinforcement learning policy updates and aligns with the discrete 1-minute simulation time grid.

---

## 2. System State Space (s_t)

At each scheduling event t, the state vector s_t is an aggregate representation of the cluster, queue, and environment:

```
s_t = [ s_queue, s_cluster, s_env ]
```

### A. Queue Pressure & Backlog Subspace (s_queue)
1. **Queue Length (`queue_len`):** Total count of waiting jobs in the queue at time t.
2. **Total Node Backlog (`queue_demand`):** Sum of `num_nodes_req` across all queued jobs.
3. **Oldest Queue Wait (`queue_oldest`):** Elapsed waiting time `max(t - submit_time)` of the most starved job.
4. **Top-K Candidate Summary:**
   * Mean requested nodes among top candidates
   * Mean requested GPUs among top candidates
   * Minimum remaining slack among top candidates

### B. Global Cluster Availability Subspace (s_cluster)
Based on Marconi 100's physical hardware (49 racks, 974 total nodes, 3,896 total GPUs):
1. **Global Idle Nodes (`total_idle_nodes`):** Free nodes across the supercomputer in range `[0, 974]`.
2. **Global Idle GPUs (`total_idle_gpus`):** Free GPUs across the supercomputer in range `[0, 3896]`.
3. **Per-Rack Idle Capacity Vector (`idle_nodes_per_rack`):** A 49-element array where element r is the count of free nodes in rack r (`[0, 20]`).
4. **Per-Rack Active Node Vector (`active_nodes_per_rack`):** A 49-element array where element r is the count of active nodes in rack r (`[0, 20]`).
5. **Cluster Utilization Rate (`utilization`):** Percentage of total nodes active:
   ```
   utilization = sum(active_nodes) / 974
   ```

### C. Environmental & Carbon Context Subspace (s_env)
1. **Grid Carbon Intensity (`ci_current`):** Current gCO2/kWh from Italy-North grid data.
2. **Rolling 24-Hour Carbon Percentile Rank (`ci_percentile`):** Relative rank of current carbon intensity against the 24-hour lookahead window (`0.0` = cleanest hour of the day, `1.0` = dirtiest hour).
3. **Zonal Cooling Headroom (`thermal_margin_A`, `thermal_margin_B`):**
   * Zone A headroom = `T_max - T_return_A` (CDZ 1 to 4, 15°C supply)
   * Zone B headroom = `T_max - T_return_B` (CDZ 5 and 6, 18°C supply)

---

## 3. RL Action Space: Quota-Based Batch Dispatch

The action space A is a discrete dispatch quota from 0 to 10:

```
A = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }
```

* **Action a_t = 0 (HOLD):** Defer admissions. Keep all waiting jobs in the queue to ride out peak carbon or high thermal stress.
* **Action a_t = m (where m in 1 to 10):** Authorize dispatching **up to m jobs** from the prioritized queue during this decision step.

### Action Masking Constraints (Hard Boundaries)
1. **Hard Deadline Protection (Anti-Starvation):**
   * Each job has an allowable delay slack:
     ```
     slack_i = (k * time_limit_i * 60) - (t - submit_time_i)
     ```
     where `time_limit_i` is declared walltime in minutes, and k is the delay factor (`k in {0.5, 1.0, 2.0}`).
   * If **any** waiting job has `slack <= 0`, **Action 0 (HOLD) is masked out**. The agent is forced to choose `m >= 1` to prevent deadline violations.
2. **Physical Capacity Upper Bound:**
   * If the cluster can only fit at most N_fit jobs given current free nodes, all actions `m > N_fit` are masked out.

---

## 4. Priority Cascade & Multi-Job Packing Loop

When the RL agent selects `a_t = m >= 1`, candidate jobs are selected and packed deterministically:

### Step 1: 3-Tier Priority Cascade
The waiting queue is sorted using three lexicographical tiebreakers:
1. **Priority 1 — Remaining Slack (Ascending):**  
   Jobs with the least remaining slack time are prioritized first (urgency and deadline defense).
2. **Priority 2 — Requested Nodes (Ascending):**  
   Smaller jobs are prioritized over larger jobs (enables backfilling and prevents queue head blocking).
3. **Priority 3 — Declared Walltime (Ascending):**  
   Shortest Processing Time (SPT) first to maximize cluster throughput.

### Step 2: Greedy Feasibility Packing Algorithm
The scheduler dispatches up to m jobs while dynamically tracking remaining capacity:

```
dispatched_count = 0
free_nodes = total_idle_nodes
free_gpus = total_idle_gpus

for job in sorted_queue:
    if dispatched_count >= m:
        break

    # Feasibility check: does the job physically fit in current headroom?
    if job.num_nodes_req <= free_nodes and job.num_gpus_req <= free_gpus:
        # 1. Deduct allocated resources
        free_nodes = free_nodes - job.num_nodes_req
        free_gpus = free_gpus - job.num_gpus_req

        # 2. Hand over to Global MLFQ for physical node binding
        global_mlfq.bind_and_start(job)

        dispatched_count = dispatched_count + 1
    else:
        # Backfilling: Skip large job that cannot fit right now,
        # continue loop to check if subsequent smaller jobs can fit!
        continue
```

---

## 5. Dual-Layer Execution Architecture

```
                      GLOBAL SYSTEM STATE
           [Grid Carbon CI, Cooling Headroom, IT Queue]
                                │
                                ▼
+---------------------------------------------------------------+
| LAYER 1: RL MACRO-SCHEDULER (Admission & Pacing)              |
|                                                               |
| - Model: D3QN / PPO                                           |
| - State: Global Aggregate Vector (~107 features)              |
| - Action: Dispatch Quota m in {0, 1, ..., 10}                 |
| - Role: Decides WHEN and HOW MANY jobs to admit.              |
+-------------------------------+-------------------------------+
                                │
                                │ Quota m (e.g., m = 3 jobs)
                                ▼
+---------------------------------------------------------------+
| PRIORITY CASCADE & CAPACITY PACKING FILTER                    |
|                                                               |
| - Sorts queue: Slack ASC -> Nodes ASC -> Walltime ASC         |
| - Packs up to m jobs that fit into free node/GPU capacity     |
| - Backfills smaller jobs if a large job cannot fit            |
+-------------------------------+-------------------------------+
                                │
                                │ Admitted Jobs
                                ▼
+---------------------------------------------------------------+
| LAYER 2: GLOBAL MLFQ (Micro Node-Binding & Execution)         |
|                                                               |
| - Single centralized instance across all 49 racks / 974 nodes |
| - Evaluates per-node state: Score = alpha*Idle - beta*Temp    |
| - Binds each job to the coolest, least-fragmented nodes       |
| - Latency: Sub-millisecond (NumPy vector operations)          |
+-------------------------------+-------------------------------+
                                │
                                ▼
                     MARCONI 100 HARDWARE
```

---

## 6. Structural Guarantees

1. **Zero Over-Subscription by Construction:**  
   Resources are subtracted dynamically in the packing loop (`free_nodes = free_nodes - job.num_nodes_req`). It is physically impossible to over-allocate nodes.
2. **Minimal Action Dimensionality:**  
   The action space has only 11 discrete choices (`0` to `10`), compared to 974 individual node outputs. This ensures fast convergence and stable reinforcement learning training.
3. **Built-in Backfilling:**  
   If a high-priority 16-node job is blocked waiting for space, the packing loop automatically backfills smaller 1-node jobs behind it without wasting cluster cycles.
4. **Clean Engineering Separation:**  
   The RL agent does not need to know about physical node IDs or temperature sensor wires; it focuses purely on macro pacing. Physical hardware binding is offloaded to the fast, deterministic MLFQ layer.
