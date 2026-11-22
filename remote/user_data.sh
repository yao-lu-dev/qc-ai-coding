#!/bin/bash
# EC2 user-data (runs once as root at first boot): install the idle guard.
# The guard stops the instance when none of our jobs has run for __IDLE_MIN__ minutes.
cat > /usr/local/bin/qc_idle_guard.sh <<'EOF'
#!/bin/bash
STATE=/var/tmp/qc_idle_minutes
LIMIT=__IDLE_MIN__
if pgrep -f "train_qlora|run_open|phase3|hf download|huggingface-cli|uv pip|pip install|setup_instance" >/dev/null \
   || [ -f /home/ubuntu/KEEP_ALIVE ]; then
  echo 0 > $STATE; exit 0
fi
n=$(( $(cat $STATE 2>/dev/null || echo 0) + 5 ))
echo $n > $STATE
if [ $n -ge $LIMIT ]; then
  echo "$(date) idle ${n} min -> shutdown" >> /var/log/qc_idle_guard.log
  echo 0 > $STATE
  shutdown -h now
fi
EOF
chmod +x /usr/local/bin/qc_idle_guard.sh
echo 0 > /var/tmp/qc_idle_minutes
echo "*/5 * * * * root /usr/local/bin/qc_idle_guard.sh" > /etc/cron.d/qc_idle_guard
