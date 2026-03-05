image="graymatics1/broadcast"
container="broadcast_myrblic"
docker stop $container
docker rm $container
docker run --gpus all \
    --restart always \
    -d \
    -v /home/ubuntu/myrblic/broadcast/src:/home/src \
    --name $container \
    --network host \
    -p 8090:8090 \
    -w /home/src/ \
    --entrypoint "/bin/bash" \
    $image \
    -c "ffserver -f server.conf" 
      
