import os, json, subprocess, time, ctypes as c, sys
from pathlib import Path
from endpoint_cpu import process_cpu, interference

uuid, uid, cpu, sibling_groups = sys.argv[1:]
groups = json.loads(sibling_groups)
os.sched_setaffinity(0,{1,2})
cores=[x for group in groups for x in group]

def read(*args):
    return subprocess.check_output(args,text=True,timeout=3).strip()

nvml=c.CDLL('libnvidia-ml.so.1')
assert nvml.nvmlInit_v2()==0
device=c.c_void_p()
assert nvml.nvmlDeviceGetHandleByUUID(uuid.encode(),c.byref(device))==0

def bus():
    result=[]
    for direction in [0,1]:
        value=c.c_uint()
        assert nvml.nvmlDeviceGetPcieThroughput(device,direction,c.byref(value))==0
        result.append(value.value)
    return result

def sample():
    fields="uuid,memory.used,utilization.gpu,clocks.sm,temperature.gpu,power.draw,clocks_event_reasons.hw_slowdown,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_power_brake_slowdown,power.limit,power.default_limit,clocks_event_reasons.applications_clocks_setting,clocks_event_reasons.sync_boost"
    state=read('nvidia-smi','-i',uuid,'--query-gpu='+fields,'--format=csv,noheader,nounits').split(', ')
    reasons=[]
    if state[0]!=uuid or state[6:8]!=['Not Active']*2 or state[9]!='Not Active': reasons.append('hardware/thermal/device')
    if list(map(float,state[10:12]))!=[72.,72.] or state[12:]!=['Not Active']*2: reasons.append('power config')
    pids=read('nvidia-smi','-i',uuid,'--query-compute-apps=pid','--format=csv,noheader,nounits').splitlines()
    tasks=[]
    for pid in pids:
        proc=Path('/proc')/pid
        try:
            owned=uid in (proc/'cgroup').read_text().replace('_','-')
            if not owned: reasons.append('foreign process '+pid)
            tasks.append([pid,owned,(proc/'comm').read_text().strip(),int((proc/'statm').read_text().split()[1]),(proc/'schedstat').read_text().strip(),sum(map(int,(proc/'stat').read_text().split()[13:15]))])
        except (FileNotFoundError,ProcessLookupError):
            continue
    if len(tasks)>1: reasons.append('multiple processes')
    ticks=Path('/proc/stat').read_text().splitlines()
    per_cpu=[list(map(int,ticks[x+1].split()[1:9])) for x in cores]
    return dict(reasons=reasons,gpu=state,pcie_kbs=bus(),tasks=tasks,cpu=per_cpu,load=os.getloadavg())

def ownership():
    pods=json.loads(read('kubectl','get','pods','-A','-o','json'))['items']
    owners=[p for p in pods if p['status']['phase'] in ('Running','Pending') and uuid in p['metadata'].get('annotations',{}).get('hami.io/vgpu-devices-allocated','')]
    return [dict(uid=p["metadata"]["uid"],
                 restarts=[c["restartCount"] for c in p["status"].get("containerStatuses",[])])
            for p in owners]


try:
    origin=time.monotonic()
    prev=origin
    idx=0
    previous=None
    external_streak=wait_streak=0
    while not Path('stop').exists():
        now=time.monotonic()
        gap=now-prev
        prev=now
        state=sample()
        state["owners"]=ownership()
        if state["owners"]!=[dict(uid=uid,restarts=[0])]:state["reasons"].append("allocation/restart")
        if gap>2:state["reasons"].append("monitor gap")
        state["ts"]=now
        if len(state["tasks"])==1 and state["tasks"][0][1]:
            try:
                state["own_cpu"]=process_cpu(state["tasks"][0][0])
            except FileNotFoundError:
                state["cpu_transition"]=True
        metric=interference(previous,state,groups,os.sysconf("SC_CLK_TCK"))
        state["interference"]=metric
        external_streak=external_streak+1 if metric and max(metric["external"])>=.20 else 0
        wait_streak=wait_streak+1 if metric and metric["wait"]>=.05 else 0
        if external_streak>=3:state["reasons"].append("sustained foreign CPU occupancy")
        if wait_streak>=3:state["reasons"].append("sustained thread scheduling wait")
        if metric and metric["throttle"]:state["reasons"].append("CPU cgroup throttled")
        previous=state
        print(json.dumps(state),flush=True)
        if state["reasons"]:
            Path("overlap").write_text(json.dumps(dict(state,ts=now)))
            raise RuntimeError(state["reasons"])
        idx+=1
        time.sleep(max(0,origin+idx-time.monotonic()))
    final=ownership()
    print(json.dumps(dict(ts=time.monotonic(),final_owners=final)),flush=True)
    if final!=[dict(uid=uid,restarts=[0])]:raise RuntimeError("exit ownership")
except BaseException as error:
    if not Path("overlap").exists():
        Path("overlap").write_text(json.dumps(dict(ts=time.monotonic(),reason=repr(error))))
    raise
