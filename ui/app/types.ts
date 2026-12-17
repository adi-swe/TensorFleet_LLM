export type Item = {
  id: string;
  name: string;
  campaign: boolean;
  backend: string;
  status: string;
  count?: number;
  expected?: number;
};
export type Job = {
  job: string;
  id: string | null;
  start_ns: number;
  end_ns: number;
  loop_start_ns: number;
  loop_end_ns: number;
  checkpoint_seconds: number;
  checkpoint_bytes?: number | null;
  checkpoint_count?: number | null;
};
export type Trial = {
  cgroup_memory?: {
    high: number | null;
    max: number | null;
    oom: number | null;
    oom_kill: number | null;
    pgscan_direct: number | null;
    some_stall_us: number | null;
    full_stall_us: number | null;
  } | null;
  directory: string;
  concurrency: number;
  valid_overlap: boolean;
  common_loop_seconds: number;
  host_cpu_percent: number | null;
  peak_host_memory_percent: number | null;
  makespan_seconds: number;
  steps_per_second: number;
  jobs: Job[];
};
export type Campaign = {
  trials: Trial[];
  requested_jobs: number[];
  steps_per_job: number;
};
export type Step = {
  attempt: number;
  step: number;
  loss: number | null;
  tokens_per_second: number | null;
  checkpoint_seconds: number | null;
};
export type Run = {
  steps: Step[];
  skipped: number;
  total: number;
  events: {
    attempt: number;
    elapsed_seconds: number;
    failed: boolean;
    decision?: { action: string };
  }[];
};
