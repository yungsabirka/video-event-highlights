using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Principal;
using System.Threading;
using System.Web.Script.Serialization;
using LibreHardwareMonitor.Hardware;

class CpuSensorReader
{
    static int Main(string[] args)
    {
        if (args.Length < 1 || args.Length > 2) return 2;
        string output = Path.GetFullPath(args[0]);
        int duration = args.Length == 2 ? int.Parse(args[1]) : 10;
        DateTime deadline = DateTime.UtcNow.AddSeconds(duration);
        var serializer = new JavaScriptSerializer();
        bool admin = new WindowsPrincipal(WindowsIdentity.GetCurrent()).IsInRole(WindowsBuiltInRole.Administrator);
        var computer = new Computer { IsCpuEnabled = true };
        try
        {
            computer.Open();
            while (true)
            {
                var sensors = new List<object>();
                bool validTemperature = false;
                foreach (var hardware in computer.Hardware)
                {
                    hardware.Update();
                    foreach (var sensor in hardware.Sensors)
                    {
                        if (!sensor.Value.HasValue) continue;
                        if (sensor.SensorType != SensorType.Temperature && sensor.SensorType != SensorType.Power && sensor.SensorType != SensorType.Load) continue;
                        float value = sensor.Value.Value;
                        if (sensor.SensorType == SensorType.Temperature && value > 0 && value < 150) validTemperature = true;
                        sensors.Add(new { name = sensor.Name, type = sensor.SensorType.ToString(), value = value, id = sensor.Identifier.ToString() });
                    }
                }
                File.AppendAllText(output, serializer.Serialize(new { utc = DateTime.UtcNow.ToString("o"), is_admin = admin, valid_cpu_temperature = validTemperature, sensors = sensors }) + Environment.NewLine);
                if (DateTime.UtcNow >= deadline || File.Exists(output + ".stop")) break;
                Thread.Sleep(2000);
            }
            return 0;
        }
        catch (Exception error)
        {
            File.AppendAllText(output, serializer.Serialize(new { error = error.ToString(), is_admin = admin }) + Environment.NewLine);
            return 1;
        }
        finally { computer.Close(); }
    }
}
