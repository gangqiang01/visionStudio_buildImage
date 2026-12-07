#!/bin/bash

BUILDPATH=`pwd`
GO_VERSION=2.0.0
PYTHON_VERSION=2.0.0
HARBORURL=172.21.73.109
PRODUCT=visionstudio


cd $BUILDPATH/studio-go/
docker build -t $HARBORURL/$PRODUCT/studio-go:v$GO_VERSION .

cd $BUILDPATH/studio-python/
docker build -t $HARBORURL/$PRODUCT/studio-python:v$PYTHON_VERSION .




