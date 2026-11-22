#!/usr/bin/env bash
# Start the GPU instance: reuse a stopped one if it exists, otherwise create it.
#   bash aws/launch.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source aws/config.sh

ID=$(qc_instance_id)
if [[ "$ID" != "None" && -n "$ID" ]]; then
  STATE=$(aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].State.Name' --output text)
  echo "existing instance $ID ($STATE)"
  [[ "$STATE" == "stopped" ]] && aws ec2 start-instances --instance-ids "$ID" >/dev/null
else
  # key pair (private key stays in .aws-local/ on this Mac)
  if [[ ! -f "$QC_KEY" ]]; then
    aws ec2 delete-key-pair --key-name "$QC_TAG" >/dev/null 2>&1 || true
    aws ec2 create-key-pair --key-name "$QC_TAG" --key-type ed25519 --query KeyMaterial --output text > "$QC_KEY"
    chmod 400 "$QC_KEY"
  fi
  # security group: SSH from this Mac's current public IP only
  VPC=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
  SG=$(aws ec2 describe-security-groups --filters "Name=group-name,Values=$QC_TAG" "Name=vpc-id,Values=$VPC" \
        --query 'SecurityGroups[0].GroupId' --output text)
  if [[ "$SG" == "None" ]]; then
    SG=$(aws ec2 create-security-group --group-name "$QC_TAG" --description "SSH for qc fine-tuning" \
          --vpc-id "$VPC" --query GroupId --output text)
  fi
  # newest AWS Deep Learning Base AMI (NVIDIA driver + CUDA, Ubuntu 24.04)
  AMI=$(aws ec2 describe-images --owners amazon \
        --filters "Name=name,Values=Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)*" "Name=state,Values=available" \
        --query 'sort_by(Images, &CreationDate)[-1].[ImageId,Name]' --output text)
  echo "AMI: $AMI"
  AMI_ID=$(echo "$AMI" | cut -f1)
  # user-data: idle guard (stops the instance after QC_IDLE_MIN minutes without our jobs running)
  UD=$(mktemp)
  sed "s/__IDLE_MIN__/$QC_IDLE_MIN/" remote/user_data.sh > "$UD"
  ID=$(aws ec2 run-instances --image-id "$AMI_ID" --instance-type "$QC_TYPE" --key-name "$QC_TAG" \
        --security-group-ids "$SG" --instance-initiated-shutdown-behavior stop \
        --block-device-mappings "[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"VolumeSize\":$QC_DISK_GB,\"VolumeType\":\"gp3\",\"Throughput\":500,\"Iops\":6000,\"DeleteOnTermination\":true}}]" \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$QC_TAG}]" "ResourceType=volume,Tags=[{Key=Name,Value=$QC_TAG}]" \
        --user-data "file://$UD" --query 'Instances[0].InstanceId' --output text)
  rm -f "$UD"
  echo "created $ID ($QC_TYPE)"
fi

# (re)authorise SSH from the current IP (it changes between networks)
SG=$(aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].SecurityGroups[0].GroupId' --output text)
MYIP=$(curl -s https://checkip.amazonaws.com | tr -d '[:space:]')
aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 22 --cidr "$MYIP/32" >/dev/null 2>&1 || true
aws ec2 wait instance-running --instance-ids "$ID"
HOST=$(qc_host)
echo "running: $ID  $HOST  (ssh allowed from $MYIP)"
for i in $(seq 1 30); do
  ssh "${QC_SSH_OPTS[@]}" "$QC_USER@$HOST" true 2>/dev/null && { echo "ssh ok"; exit 0; }
  sleep 10
done
echo "ssh not reachable yet; try: bash aws/ssh.sh"
