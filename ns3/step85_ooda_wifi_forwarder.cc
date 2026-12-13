// Step85 ns-3 adapter: root-originated OODA information forwarding over ad-hoc Wi-Fi.
// Input CSV rows are root,<label>; node,<label>; edge,<source>,<target>.
// This is a model-conditioned network simulation, not a physical-radio experiment.

#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/wifi-module.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace ns3;

namespace
{

constexpr uint16_t kBasePort = 16000;

struct TopologyInput
{
    std::string root;
    std::vector<std::string> nodes;
    std::vector<std::pair<std::string, std::string>> edges;
};

std::vector<std::string>
SplitCsv(const std::string& value)
{
    std::vector<std::string> cells;
    std::stringstream stream(value);
    std::string cell;
    while (std::getline(stream, cell, ','))
    {
        cells.push_back(cell);
    }
    return cells;
}

TopologyInput
ReadTopology(const std::string& path)
{
    std::ifstream input(path);
    if (!input)
    {
        throw std::runtime_error("cannot read topology file");
    }
    TopologyInput topology;
    std::string line;
    while (std::getline(input, line))
    {
        if (line.empty())
        {
            continue;
        }
        const auto cells = SplitCsv(line);
        if (cells.size() < 2)
        {
            throw std::runtime_error("malformed topology row");
        }
        if (cells.at(0) == "root")
        {
            topology.root = cells.at(1);
        }
        else if (cells.at(0) == "node")
        {
            topology.nodes.push_back(cells.at(1));
        }
        else if (cells.at(0) == "edge" && cells.size() == 3)
        {
            topology.edges.emplace_back(cells.at(1), cells.at(2));
        }
        else
        {
            throw std::runtime_error("unknown topology row");
        }
    }
    std::sort(topology.nodes.begin(), topology.nodes.end());
    topology.nodes.erase(std::unique(topology.nodes.begin(), topology.nodes.end()), topology.nodes.end());
    if (topology.nodes.empty() || topology.root.empty() ||
        !std::binary_search(topology.nodes.begin(), topology.nodes.end(), topology.root))
    {
        throw std::runtime_error("root/nodes topology contract invalid");
    }
    for (const auto& [source, target] : topology.edges)
    {
        if (!std::binary_search(topology.nodes.begin(), topology.nodes.end(), source) ||
            !std::binary_search(topology.nodes.begin(), topology.nodes.end(), target))
        {
            throw std::runtime_error("edge contains unknown node");
        }
    }
    return topology;
}

double
Percentile95(std::vector<double> values)
{
    if (values.empty())
    {
        return std::numeric_limits<double>::quiet_NaN();
    }
    std::sort(values.begin(), values.end());
    const auto index = static_cast<size_t>(std::ceil(0.95 * static_cast<double>(values.size()))) - 1;
    return values.at(index);
}

class OodaForwarder
{
  public:
    OodaForwarder(const TopologyInput& topology,
                  uint32_t sequenceCount,
                  uint32_t payloadBytes,
                  Time packetInterval,
                  Time deadline,
                  const Ipv4InterfaceContainer& interfaces,
                  const NodeContainer& nodes)
        : m_topology(topology),
          m_sequenceCount(sequenceCount),
          m_payloadBytes(payloadBytes),
          m_packetInterval(packetInterval),
          m_deadline(deadline),
          m_interfaces(interfaces),
          m_nodes(nodes),
          m_seen(topology.nodes.size()),
          m_delivered(topology.nodes.size(), 0)
    {
        for (uint32_t index = 0; index < m_topology.nodes.size(); ++index)
        {
            m_index.emplace(m_topology.nodes.at(index), index);
        }
        m_rootIndex = m_index.at(m_topology.root);
        m_outgoing.resize(m_topology.nodes.size());
        for (const auto& [source, target] : m_topology.edges)
        {
            m_outgoing.at(m_index.at(source)).push_back(m_index.at(target));
        }
    }

    void Install()
    {
        for (uint32_t index = 0; index < m_topology.nodes.size(); ++index)
        {
            auto socket = Socket::CreateSocket(m_nodes.Get(index), UdpSocketFactory::GetTypeId());
            socket->Bind(InetSocketAddress(Ipv4Address::GetAny(), kBasePort + index));
            socket->SetRecvCallback(MakeCallback(&OodaForwarder::Receive, this));
            m_sockets.push_back(socket);
        }
    }

    void Start(Time when)
    {
        Simulator::Schedule(when, &OodaForwarder::GenerateSequence, this, 0);
    }

    void WriteMetrics(std::ostream& output) const
    {
        const uint32_t followerCount = static_cast<uint32_t>(m_topology.nodes.size()) - 1;
        const double denominator = static_cast<double>(followerCount) * static_cast<double>(m_sequenceCount);
        uint64_t totalDelivered = 0;
        uint32_t minimumDelivered = m_sequenceCount;
        for (uint32_t index = 0; index < m_delivered.size(); ++index)
        {
            if (index != m_rootIndex)
            {
                totalDelivered += m_delivered.at(index);
                minimumDelivered = std::min(minimumDelivered, m_delivered.at(index));
            }
        }
        const double meanDelivery = denominator == 0.0 ? 0.0 : totalDelivered / denominator;
        const double minDelivery = m_sequenceCount == 0 ? 0.0 :
            static_cast<double>(minimumDelivered) / static_cast<double>(m_sequenceCount);
        const double deadlineSuccess = denominator == 0.0 ? 0.0 :
            static_cast<double>(m_deadlineDeliveries) / denominator;
        output << std::fixed << std::setprecision(12);
        output << "\"root_sequence_delivery_rate_mean\":" << meanDelivery << ',';
        output << "\"root_sequence_delivery_rate_min\":" << minDelivery << ',';
        output << "\"p95_first_arrival_latency_ms\":" << Percentile95(m_latenciesMs) << ',';
        output << "\"deadline_success_rate\":" << deadlineSuccess << ',';
        output << "\"logical_forwarded_hop_packets\":" << m_forwardedHopPackets << ',';
        output << "\"logical_received_udp_packets\":" << m_receivedUdpPackets;
    }

  private:
    void GenerateSequence(uint32_t sequence)
    {
        if (sequence >= m_sequenceCount)
        {
            return;
        }
        auto packet = Create<Packet>(m_payloadBytes);
        SeqTsHeader header;
        header.SetSeq(sequence);
        packet->AddHeader(header);
        m_seen.at(m_rootIndex).insert(sequence);
        Forward(m_rootIndex, packet);
        Simulator::Schedule(m_packetInterval, &OodaForwarder::GenerateSequence, this, sequence + 1);
    }

    void Receive(Ptr<Socket> socket)
    {
        const auto socketPosition = std::find(m_sockets.begin(), m_sockets.end(), socket);
        if (socketPosition == m_sockets.end())
        {
            throw std::runtime_error("received data on an unknown forwarding socket");
        }
        const uint32_t index = static_cast<uint32_t>(std::distance(m_sockets.begin(), socketPosition));
        Address sender;
        while (auto packet = socket->RecvFrom(sender))
        {
            ++m_receivedUdpPackets;
            SeqTsHeader header;
            packet->RemoveHeader(header);
            const uint32_t sequence = header.GetSeq();
            const auto [_, inserted] = m_seen.at(index).insert(sequence);
            if (!inserted)
            {
                continue;
            }
            if (index != m_rootIndex)
            {
                const double latencyMs = (Simulator::Now() - header.GetTs()).GetSeconds() * 1000.0;
                m_latenciesMs.push_back(latencyMs);
                ++m_delivered.at(index);
                if ((Simulator::Now() - header.GetTs()) <= m_deadline)
                {
                    ++m_deadlineDeliveries;
                }
            }
            packet->AddHeader(header);
            // Defer to the next same-time event so FlowMonitor observes this receipt before relay.
            Simulator::ScheduleNow(&OodaForwarder::Forward, this, index, packet);
        }
    }

    void Forward(uint32_t sourceIndex, const Ptr<Packet>& packet)
    {
        for (const uint32_t targetIndex : m_outgoing.at(sourceIndex))
        {
            ++m_forwardedHopPackets;
            m_sockets.at(sourceIndex)->SendTo(
                packet->Copy(),
                0,
                InetSocketAddress(m_interfaces.GetAddress(targetIndex), kBasePort + targetIndex));
        }
    }

    TopologyInput m_topology;
    uint32_t m_sequenceCount;
    uint32_t m_payloadBytes;
    Time m_packetInterval;
    Time m_deadline;
    Ipv4InterfaceContainer m_interfaces;
    NodeContainer m_nodes;
    std::map<std::string, uint32_t> m_index;
    uint32_t m_rootIndex{};
    std::vector<std::vector<uint32_t>> m_outgoing;
    std::vector<Ptr<Socket>> m_sockets;
    std::vector<std::unordered_set<uint32_t>> m_seen;
    std::vector<uint32_t> m_delivered;
    std::vector<double> m_latenciesMs;
    uint64_t m_deadlineDeliveries{};
    uint64_t m_forwardedHopPackets{};
    uint64_t m_receivedUdpPackets{};
};

} // namespace

int
main(int argc, char* argv[])
{
    std::string topologyPath;
    std::string outputPath;
    uint32_t seed = 8501;
    uint32_t sequenceCount = 100;
    uint32_t payloadBytes = 256;
    double packetIntervalSeconds = 0.05;
    double deadlineSeconds = 0.25;
    double rootStartSeconds = 3.0;
    double simulationStopSeconds = 12.0;
    CommandLine commandLine(__FILE__);
    commandLine.AddValue("topology", "CSV topology input path", topologyPath);
    commandLine.AddValue("output", "JSON output path", outputPath);
    commandLine.AddValue("seed", "ns-3 RNG seed", seed);
    commandLine.AddValue("sequenceCount", "number of root-originated sequences", sequenceCount);
    commandLine.AddValue("payloadBytes", "UDP payload bytes per root sequence", payloadBytes);
    commandLine.AddValue("packetIntervalSeconds", "root packet interval in seconds", packetIntervalSeconds);
    commandLine.AddValue("deadlineSeconds", "first-arrival deadline in seconds", deadlineSeconds);
    commandLine.AddValue("rootStartSeconds", "root traffic start time in seconds", rootStartSeconds);
    commandLine.AddValue("simulationStopSeconds", "simulation stop time in seconds", simulationStopSeconds);
    commandLine.Parse(argc, argv);
    if (topologyPath.empty() || outputPath.empty())
    {
        std::cerr << "topology and output are required" << std::endl;
        return 2;
    }

    try
    {
        RngSeedManager::SetSeed(seed);
        RngSeedManager::SetRun(1);
        const TopologyInput topology = ReadTopology(topologyPath);

        WifiHelper wifi;
        wifi.SetStandard(WIFI_STANDARD_80211n);
        YansWifiChannelHelper channel;
        channel.SetPropagationDelay("ns3::ConstantSpeedPropagationDelayModel");
        channel.AddPropagationLoss("ns3::LogDistancePropagationLossModel", "Exponent", DoubleValue(3.0));
        channel.AddPropagationLoss("ns3::NakagamiPropagationLossModel",
                                   "m0",
                                   DoubleValue(1.5),
                                   "m1",
                                   DoubleValue(1.0),
                                   "m2",
                                   DoubleValue(1.0));
        YansWifiPhyHelper phy;
        phy.Set("ChannelSettings", StringValue("{0, 20, BAND_2_4GHZ, 0}"));
        phy.SetChannel(channel.Create());
        WifiMacHelper mac;
        mac.SetType("ns3::AdhocWifiMac");

        NodeContainer nodes;
        nodes.Create(topology.nodes.size());
        MobilityHelper mobility;
        Ptr<ListPositionAllocator> positions = CreateObject<ListPositionAllocator>();
        for (uint32_t index = 0; index < topology.nodes.size(); ++index)
        {
            positions->Add(Vector(10.0 * (index % 6), 10.0 * (index / 6), 0.0));
        }
        mobility.SetPositionAllocator(positions);
        mobility.SetMobilityModel("ns3::ConstantPositionMobilityModel");
        mobility.Install(nodes);
        NetDeviceContainer devices = wifi.Install(phy, mac, nodes);
        InternetStackHelper internet;
        internet.Install(nodes);
        Ipv4AddressHelper ipv4;
        ipv4.SetBase("10.85.0.0", "255.255.255.0");
        Ipv4InterfaceContainer interfaces = ipv4.Assign(devices);

        OodaForwarder activeForwarder(
            topology,
            sequenceCount,
            payloadBytes,
            Seconds(packetIntervalSeconds),
            Seconds(deadlineSeconds),
            interfaces,
            nodes);
        activeForwarder.Install();
        FlowMonitorHelper flowMonitorHelper;
        Ptr<FlowMonitor> monitor = flowMonitorHelper.InstallAll();
        activeForwarder.Start(Seconds(rootStartSeconds));
        Simulator::Stop(Seconds(simulationStopSeconds));
        Simulator::Run();
        monitor->CheckForLostPackets();

        uint64_t udpTx = 0;
        uint64_t udpRx = 0;
        uint64_t udpLost = 0;
        uint64_t udpRxBytes = 0;
        double delaySeconds = 0.0;
        double jitterSeconds = 0.0;
        const auto classifier = DynamicCast<Ipv4FlowClassifier>(flowMonitorHelper.GetClassifier());
        for (const auto& [flowId, statistics] : monitor->GetFlowStats())
        {
            const auto tuple = classifier->FindFlow(flowId);
            if (tuple.protocol == 17 && tuple.destinationPort >= kBasePort &&
                tuple.destinationPort < kBasePort + topology.nodes.size())
            {
                udpTx += statistics.txPackets;
                udpRx += statistics.rxPackets;
                udpLost += statistics.lostPackets;
                udpRxBytes += statistics.rxBytes;
                delaySeconds += statistics.delaySum.GetSeconds();
                jitterSeconds += statistics.jitterSum.GetSeconds();
            }
        }

        std::ofstream output(outputPath);
        if (!output)
        {
            throw std::runtime_error("cannot create output file");
        }
        output << std::fixed << std::setprecision(12);
        output << '{' << "\"seed\":" << seed << ',';
        output << "\"node_count\":" << topology.nodes.size() << ',';
        output << "\"root_node\":\"" << topology.root << "\",";
        activeForwarder.WriteMetrics(output);
        output << ",\"flowmonitor_udp_tx_packets\":" << udpTx;
        output << ",\"flowmonitor_udp_rx_packets\":" << udpRx;
        output << ",\"flowmonitor_udp_loss_rate\":"
               << (udpTx == 0 ? 0.0 : static_cast<double>(udpLost) / static_cast<double>(udpTx));
        output << ",\"flowmonitor_mean_delay_ms\":"
               << (udpRx == 0 ? 0.0 : 1000.0 * delaySeconds / static_cast<double>(udpRx));
        output << ",\"flowmonitor_mean_jitter_ms\":"
               << (udpRx <= 1 ? 0.0 : 1000.0 * jitterSeconds / static_cast<double>(udpRx - 1));
        output << ",\"flowmonitor_throughput_kbps\":"
               << (static_cast<double>(udpRxBytes) * 8.0 /
                   (simulationStopSeconds - rootStartSeconds) / 1000.0)
               << '}';
        output << std::endl;
        Simulator::Destroy();
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "step85 ns-3 adapter error: " << error.what() << std::endl;
        Simulator::Destroy();
        return 3;
    }
}
