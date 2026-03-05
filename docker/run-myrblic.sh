# image="graymatics1/hydrabad4"
image="graymatics1/lucknow"
container="Myrblic-server"
src="/home/ubuntu/myrblic/src"
vid="/home/ubuntu/mta-x64/dockerDeployment/resources"
resources="/home/ubuntu/mta-x64/dockerDeployment/resources"
mysqldb="multi_tenant"
mysqlip="127.0.0.1"    
serverip="54.81.100.185"    #"54.156.101.153"
docker stop $container
docker rm $container
docker run --gpus all\
    --restart always \
    -it \
    -v $src:/home/src/ \
    -v $vid:/home/videos/ \
    -v $resources:/home/resources/ \
    -e MYSQL_DB=$mysqldb \
    -e MYSQL_IP=$mysqlip \
    -e SERVER_IP=$serverip \
    --name $container \
    -w /home/src/ \
    --network host \
    --entrypoint "/bin/bash" \
    $image 
    #-c "bash run.sh"
