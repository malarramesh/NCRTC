image="graymatics1/hydrabad4"
container="VMMM-server"
src="/home/ubuntu/VMM/src"
vid="/home/ubuntu/mta_x64/dockerDeployment/resources"
resources="/home/ubuntu/mta_x64/dockerDeployment/resources"
mysqldb="multi_tenant"
#mysqlip="127.0.0.1"
mysqlip="172.30.1.53"
serverip="54.156.101.153"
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
