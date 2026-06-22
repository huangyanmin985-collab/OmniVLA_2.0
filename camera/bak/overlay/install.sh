#!/bin/bash

## add dtbo
sudo cp dtb/tegra234-camera-ces-gmsl2x12-overlay.dtbo /boot/

## copy tegra-camera.ko file ##
tegra_camera_dir=/lib/modules/$(uname -r)/updates/drivers/media/platform/tegra/camera/
if [ ! -f $tegra_camera_dir/tegra-camera.ko.bak ];then
	echo "backup tegra-camera.ko"
	sudo cp $tegra_camera_dir/tegra-camera.ko $tegra_camera_dir/tegra-camera.ko.bak
fi

## copy nvhost-nvcsi-t194.ko file ##
nvhost_nvcsi_t194_dir=/lib/modules/$(uname -r)/updates/drivers/video/tegra/host/nvcsi/
if [ ! -f $nvhost_nvcsi_t194_dir/nvhost-nvcsi-t194.ko.bak ];then
	echo "backup nvhost-nvcsi-t194.ko"
	sudo cp $nvhost_nvcsi_t194_dir/nvhost-nvcsi-t194.ko $nvhost_nvcsi_t194_dir/nvhost-nvcsi-t194.ko.bak
fi

## update ko
sudo cp ko/tegra-camera.ko /lib/modules/$(uname -r)/updates/drivers/media/platform/tegra/camera/
sudo cp ko/nvhost-nvcsi-t194.ko /lib/modules/$(uname -r)/updates/drivers/video/tegra/host/nvcsi/

## add camera.ko file ##
sudo cp ko/camera.ko /lib/modules/$(uname -r)/updates/drivers/media/i2c/


sudo /opt/nvidia/jetson-io/config-by-hardware.py -n 2="Jetson CES CES-AGON-G2-A1 JAOYK GMSL2x12"

sudo depmod
sync




