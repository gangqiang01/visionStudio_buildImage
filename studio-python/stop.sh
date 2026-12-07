#!/bin/bash
pid_python=` ps -ef | grep "/opt/EdgeMindStudio/studio-python/run.py" | grep -v grep | awk '{print$2}'`
echo "1. python pid is: $pid_python, kill it!"
kill $pid_python


