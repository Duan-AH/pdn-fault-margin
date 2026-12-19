# Use one OpenROAD process for the loaded grid and the grouped geometric probes.
set flow /OpenROAD-flow-scripts/flow
set p $flow/platforms/nangate45
if {$::env(CHIP) eq "tinyrocket"} {
    read_liberty $flow/designs/nangate45/tinyRocket/fakeram45_64x32.lib
}
read_liberty $p/lib/NangateOpenCellLibrary_typical.lib
read_db /input/3_place.odb
read_sdc /input/3_place.sdc
global_connect
set block [ord::get_db_block]
set sw [lindex [[$block findNet VDD] getSWires] 0]
set metal [[[ord::get_db] getTech] findLayer metal4]
file copy $p/lef/NangateOpenCellLibrary.tech.lef /out/tech.lef
write_def /out/base.def
set f [open /out/pg_shapes.tsv w]
puts $f [join {net type layer name xl yl xh yh center} "\t"]
foreach net {VDD VSS} {
    foreach wire [[$block findNet $net] getSWires] {
        foreach s [$wire getWires] {
            set name NA
            set center NA
            if {[$s isVia]} {
                set type via
                set v [$s getBlockVia]
                if {$v eq "NULL"} { set v [$s getTechVia] }
                set name [$v getName]
                set layer [[$v getBottomLayer] getName]
                set center [$s getViaXY]
            } else {
                set type metal
                set layer [[$s getTechLayer] getName]
            }
            puts $f [join [list $net $type $layer $name [$s xMin] [$s yMin] [$s xMax] [$s yMax] $center] "\t"]
        }
    }
}
close $f

proc sync_host {ready requested} {
    close [open /out/$ready w]
    set deadline [expr {[clock seconds]+240}]
    while {![file exists /out/$requested]} {
        if {[file exists /out/abort] || [clock seconds]>$deadline} {
            error "No host response for $requested"
        }
        after 10
    }
}
sync_host geometry_ready selection_ready
set f [open /out/selection.tsv r]
gets $f header
while {[gets $f line]>=0} {
    lassign [split $line "\t"] idx x y nx name1 name2 name3
    set sites($idx) [list $x $y $nx $name1 $name2 $name3]
}
close $f

proc insert_site {id} {
    global sites sw metal block
    lassign $sites($id) x y nx name1 name2 name3
    set xlo [expr {min($x,$nx)-480}]
    set xhi [expr {max($x,$nx)+480}]
    set stub [odb::dbSBox_create $sw $metal $xlo [expr {$y-1400}] $xhi [expr {$y+1400}] STRIPE]
    set boxes [list $stub]
    foreach name [list $name1 $name2 $name3] {
        set v [$block findVia $name]
        if {$v eq "NULL"} {error "Missing via $name"}
        set box [odb::dbSBox_create $sw $v $nx $y STRIPE]
        if {$box eq "NULL"} {error "Could not insert $name"}
        lappend boxes $box
    }
    return $boxes
}

proc extract {id args} {
    file mkdir /out/$id
    analyze_power_grid -net VDD -source_type FULL {*}$args
    write_pg_spice -net VDD -source_type FULL /out/$id/pdn.sp
}

set_propagated_clock [all_clocks]
set_pdnsim_net_voltage -net VDD -voltage 1.1
extract patch_base

# Probe only conductor changes. Keep one VDD terminal and invalidate cached
# terminal segments with a reversible edit before collecting the reference.
set kept 0
foreach inst [$block getInsts] {
    if {!$kept && [$inst findITerm VDD] ne "NULL"} {
        set kept 1
        continue
    }
    odb::dbInst_destroy $inst
}
foreach box [lreverse [insert_site u000]] {odb::dbSBox_destroy $box}
extract probe_base
sync_host probe_ready requests.tsv
set f [open /out/requests.tsv r]
while {[gets $f line]>=0} {
    set row [split $line "\t"]
    set boxes {}
    foreach site [lrange $row 1 end] {lappend boxes {*}[insert_site $site]}
    extract [lindex $row 0] -allow_reuse
    foreach box [lreverse $boxes] {odb::dbSBox_destroy $box}
}
close $f
