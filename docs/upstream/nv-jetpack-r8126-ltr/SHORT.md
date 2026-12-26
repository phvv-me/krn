Reply to https://forums.developer.nvidia.com/t/391163 ("Thor devkit RTL8126 (r8126) lost after PCIe CmpltTO/DPC on
JetPack 7.2.2"), where NVIDIA wrote on December 15 that it reproduced the problem.

I see the same on a Thor developer kit with JetPack 7.2.2 (r8126 10.016.00-NAPI-PTP-RSS, srcversion
39CBB20F6B0E53BF39D1422): 3 losses in 10 days, after 3.7 days, 6.8 hours and 24 hours of uptime. Each is a completion
timeout and a DPC containment on port 0002:00:00.0. The driver had reset the card 8 times before them (`esd_flag`).

One more detail points to LTR. After a loss I removed the card and scanned the bus again. The card came back with an
address of zeros, and 4 seconds after its driver started the port cut it off again:

    pci 0002:01:00.0: [10ec:8126] type 00 class 0x020000 PCIe Endpoint
    r8126 0002:01:00.0 (unnamed net_device) (uninitialized): Invalid ether addr 00:00:00:00:00:00
    pcieport 0002:00:00.0: DPC: containment event, status:0x3f01: unmasked uncorrectable error detected
    pcieport 0002:00:00.0:    [20] UnsupReq               (First)
    pcieport 0002:00:00.0: AER:   TLP Header: 34008000 01000010 00000000 90039003
    r8126 0002:01:00.0: AER: can't recover (no error_detected callback)

That header is a message with code 0x10, Latency Tolerance Reporting, from 01:00.0. The port refuses it as an
unsupported request, so once the link has gone down a scan alone cannot bring the card back. In 17 days of journal
the refusal is only in the 3 boots with a loss.

I now clear LTR_EN on the card at boot and every minute (`setpci -s 0002:01:00.0 CAP_EXP+0x28.w=0000:0400`). Is a fix
planned in the driver, or in the port's LTR setting, for the next release?
