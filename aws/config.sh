# Shared settings for the aws/*.sh helpers (run on Yao's Mac, from the repo root).
export AWS_REGION="${AWS_REGION:-us-east-1}"
export AWS_DEFAULT_REGION="$AWS_REGION"
QC_TAG="qc-finetune"                       # Name tag of the instance, key pair and security group
QC_TYPE="${QC_TYPE:-g6e.xlarge}"           # 1x L40S 48 GB, 4 vCPU, 32 GB RAM; ~$1.86/h on-demand (2026-11)
QC_DISK_GB="${QC_DISK_GB:-300}"            # gp3 root volume: both model copies (~85 GB) + venvs + runs/adapters
QC_IDLE_MIN="${QC_IDLE_MIN:-30}"           # instance stops itself after this many idle minutes
QC_LOCAL="${QC_LOCAL:-.aws-local}"         # key file + state, never committed (.gitignore)
QC_KEY="$QC_LOCAL/$QC_TAG.pem"
QC_USER="ubuntu"
QC_REMOTE_DIR="qc-ai-coding"
mkdir -p "$QC_LOCAL"

qc_instance_id() {   # newest non-terminated instance with our tag
  aws ec2 describe-instances --filters "Name=tag:Name,Values=$QC_TAG" \
    "Name=instance-state-name,Values=pending,running,stopping,stopped" \
    --query 'sort_by(Reservations[].Instances[], &LaunchTime)[-1].InstanceId' --output text
}
qc_host() {
  aws ec2 describe-instances --instance-ids "$(qc_instance_id)" \
    --query 'Reservations[0].Instances[0].PublicDnsName' --output text
}
QC_SSH_OPTS=(-i "$QC_KEY" -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$QC_LOCAL/known_hosts"
             -o ServerAliveInterval=30 -o ConnectTimeout=15)
