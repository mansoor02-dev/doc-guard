import time

jobs = [
    {'job_id': 1, 'status': 'queued', 'attempts': 0},
    {'job_id': 2, 'status': 'queued', 'attempts': 0, 'should_fail': True},
]

def claim_job():
    for job in jobs:
        if job['status'] == 'queued':
            job['status'] = 'running'
            job['attempts'] += 1
        
            return job
    return None

def process(job):
    time.sleep(1)
    if job.get('should_fail') == True:
        raise RuntimeError("Job Crashed")

while (job := claim_job()):
    try:
        process(job)
        job['status'] = 'done'
    except Exception as e:
        job['error'] = str(e)
        job['status'] = 'queued' if job['attempts'] < 3 else 'failed' 

print(jobs)
