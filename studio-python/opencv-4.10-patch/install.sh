#!/bin/bash -x

cp -f opencv-4.10.tar.gz /usr/local/
cp -f *.deb  /usr/local/

cd /usr/local/
tar -pxvf opencv-4.10.tar.gz >/dev/null 2>&1

dpkg -i *.deb

echo "/usr/local/opencv-4.10/lib" >> /etc/ld.so.conf.d/opencv-4.10.conf

cp -f /usr/local/opencv-4.10/lib/pkgconfig/opencv4.pc  /lib/aarch64-linux-gnu/pkgconfig
cp -f /usr/local/opencv-4.10/lib/pkgconfig/opencv4.pc /lib/pkgconfig/opencv4.pc
cp -f /usr/local/opencv-4.10/bin/opencv_version /usr/bin/opencv_version

ln -s /usr/local/opencv-4.10/lib/python3.10/dist-packages/cv2/python-3.10/cv2.cpython-310-aarch64-linux-gnu.so  /usr/local/lib/python3.10/dist-packages/cv2.so

ldconfig
