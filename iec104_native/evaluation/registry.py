"""Versioned, bounded rule inventory. Exercise coverage != IEC standard coverage."""
RULES = {
 'asdu_header':('message','ASDU header present'),
 'type_support':('message','implemented TypeID'),
 'object_count':('message','nonzero number of objects'),
 'object_length':('message','VSQ/addressing matches element bytes'),
 'system_command_vsq':('message','single object, SQ=0 for system commands'),
 'type_cot':('message','broad type/cause-family compatibility'),
 'common_address':('message','CA zero is unused'),
 'ioa_overflow':('message','sequential IOA does not wrap 24 bits'),
 'system_command_ioa':('message','system command IOA=0'),
 'negative_request':('message','request must not carry negative-confirmation flag'),
 'qoi':('message','supported interrogation qualifier'),
 'quality_reserved':('message','quality/status reserved bits'),
 'time_reserved':('message','CP56 reserved bits'),
 'time_value':('message','valid-flagged CP56 calendar/ranges'),
 'apci_reserved':('message','I-frame APCI reserved bit'),
 's_control':('message','S control word and length'),
 'u_control':('message','U function, reserved bits and length'),
 'send_sequence':('sequence','15-bit send sequence progression'),
 'receive_sequence_backward':('sequence','same-direction acknowledgement monotonicity'),
}
INTERACTION_FAMILIES = ('link_transaction','interrogation','clock_sync','interrogation_data',
                        'transfer_state','acknowledgement','deactivation')
SOURCES = {
 'iec_conformance_scope':'https://webstore.iec.ch/en/publication/25058',
 'implementation_reference':'https://github.com/mz-automation/lib60870/blob/master/user_guide.adoc',
 'information_object_encoding':'https://github.com/mz-automation/lib60870/blob/master/lib60870-C/src/iec60870/cs101/cs101_information_objects.c',
 'step_position_element':'https://infosys.beckhoff.com/content/1031/ts650x_tcplc_iec60870-5-10x/11728931723.html',
 'device_specific_matrix_example':'https://support.weidmueller.com/online-documentation/latest/322745/files/Interoperability60870/IEC60870-5-104/IEC60870-5-104.html',
 'clock_confirmation_example':'https://github.com/mz-automation/lib60870/blob/master/lib60870-C/examples/cs104_server/simple_server.c',
 'capture_offload':'https://www.wireshark.org/docs/wsug_html/',
}


def inventory():
    return {key:dict(group=group,description=description,scope='implemented subset; not IEC certification')
            for key,(group,description) in RULES.items()}
