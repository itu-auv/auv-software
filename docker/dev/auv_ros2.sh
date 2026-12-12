# Connects a terminal to the vehicle's ROS 2, the way the old ROS 1 `auv` alias did.
# Source it from .bashrc / .zshrc, after the ROS setup files. Works in bash and zsh.
#
#   (new terminal)   simulation: domain 0, only this computer
#   auv              this terminal talks to the vehicle over the tether
#   auv off          back to simulation
#   auv status       show the current mode
#
# The tether needs an address in 192.168.1.0/24 on your computer (not .101, that is the vehicle).

AUV_VEHICLE_IP="${AUV_VEHICLE_IP:-192.168.1.101}"
AUV_VEHICLE_DOMAIN="${AUV_VEHICLE_DOMAIN:-42}"   # same as ~/ros_dds.env on the vehicle
AUV_SIM_DOMAIN="${AUV_SIM_DOMAIN:-0}"

# $1: mode, $2: domain, $3: attributes of the only network interface DDS may use
_auv_set() {
    export AUV_ROS_MODE="$1"
    export ROS_DOMAIN_ID="$2"
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    export CYCLONEDDS_URI="<CycloneDDS><Domain Id=\"any\"><General><Interfaces><NetworkInterface $3/></Interfaces></General><Discovery><MaxAutoParticipantIndex>200</MaxAutoParticipantIndex></Discovery><Internal><SocketReceiveBufferSize max=\"8MB\"/></Internal></Domain></CycloneDDS>"
    unset ROS_LOCALHOST_ONLY ROS_AUTOMATIC_DISCOVERY_RANGE ROS_STATIC_PEERS
}

_auv_sim() { _auv_set sim "$AUV_SIM_DOMAIN" 'name="lo" multicast="true"'; }

# Prints this computer's tether address, if the vehicle answers on the tether.
_auv_tether_ip() {
    python3 - "$AUV_VEHICLE_IP" <<'PY' 2>/dev/null
import socket, sys
vehicle = sys.argv[1]
own = socket.create_connection((vehicle, 22), timeout=3).getsockname()[0]
# Another subnet means the answer came through Wi-Fi or a VPN, not the tether.
if own.rsplit(".", 1)[0] != vehicle.rsplit(".", 1)[0]:
    sys.exit(1)
print(own)
PY
}

auv() {
    case "${1:-on}" in
        on)
            local ip
            if ! ip="$(_auv_tether_ip)" || [ -z "$ip" ]; then
                echo "auv: vehicle ($AUV_VEHICLE_IP) not reachable over the tether; this terminal is unchanged (${AUV_ROS_MODE:-unset})." >&2
                echo "auv: is the cable in, and does your ethernet have an address in ${AUV_VEHICLE_IP%.*}.0/24?" >&2
                return 1
            fi
            _auv_set vehicle "$AUV_VEHICLE_DOMAIN" "address=\"$ip\""
            # A daemon started before the cable was plugged in keeps showing an old topic list.
            ros2 daemon stop >/dev/null 2>&1
            echo "auv: VEHICLE (domain $ROS_DOMAIN_ID, my address $ip)"
            ;;
        off)
            _auv_sim
            echo "auv: simulation (domain $ROS_DOMAIN_ID, this computer only)"
            ;;
        status)
            echo "auv: ${AUV_ROS_MODE:-unset} (domain ${ROS_DOMAIN_ID:-0})"
            ;;
        *)
            echo "usage: auv [on|off|status]" >&2
            return 2
            ;;
    esac
}

# New terminals start in simulation; a shell opened inside an `auv` terminal keeps its mode.
if [ -z "${AUV_ROS_MODE:-}" ]; then _auv_sim; fi
