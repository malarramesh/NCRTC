image="graymaticsinc/trt-mtcnn:v1_8.9"
container="fr_server_kelvin"
path="/home/ubuntu/myrblic/docker/face_analytics_server"

echo $container started.

docker stop $container
docker rm $container
docker run --gpus all \
    -ti \
    --restart always \
    --name $container \
    -v $path:/home/src \
    --network host \
    --entrypoint "/bin/bash" \
    -w /home/src/ \
    $image
    
