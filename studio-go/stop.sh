#!/bin/bash

pid_go=`ps -ef | grep "EdgeMind-Studio-ARM64" | grep -v grep | awk '{print$2}'`
echo "2. go pid is: $pid_go, kill it!"
kill $pid_go

